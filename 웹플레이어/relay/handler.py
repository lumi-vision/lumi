"""LUMI competition relay on AWS Lambda. Persist counters and request digests only."""
import base64, datetime as dt, hashlib, hmac, json, os, time, urllib.error, urllib.request
import boto3
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives import hashes
from prompts import (SCENE_SYSTEM_PROMPT, OBSERVATION_SYSTEM_PROMPT, SUBTITLE_SYSTEM_PROMPT, CAPTION_PROMPT,
                     SCENE_SCHEMA, OBSERVATION_SCHEMA, SUBTITLE_SCHEMA, chat_request, CHAT_MAX_OUTPUT_TOKENS)

TABLE = os.environ['TABLE']
PARAM = os.environ['PARAM']
ddb = boto3.client('dynamodb')
ssm = boto3.client('ssm')
PRIVATE = None
def load_secret():
    global PRIVATE,TICKET,API_KEY
    if PRIVATE is not None:
        return
    config=json.loads(ssm.get_parameter(Name=PARAM,WithDecryption=True)['Parameter']['Value'])
    TICKET=config['ticket']
    API_KEY=config['api']
    PRIVATE=X25519PrivateKey.from_private_bytes(bytes.fromhex(config['private']))

def n(x):
    return {'N':str(x)}

def row(key):
    return {'pk':{'S':key}}

def reserve(uid,op):
    now=int(time.time())
    if now>=END:return 410
    try:
        ddb.transact_write_items(TransactItems=[
          {'Update':{'TableName':TABLE,'Key':row('budget'),
           'UpdateExpression':'ADD spent :amount',
           'ConditionExpression':'spent <= :max AND enabled = :yes',
           'ExpressionAttributeValues':{':amount':n(RESERVE),':max':n(LIMIT-RESERVE),':yes':{'BOOL':True}}}},
          {'Put':{'TableName':TABLE,'Item':{**row(uid.hex()),'units':n(RESERVE),'op':{'S':op},'ttl':n(now+1800)},
                  'ConditionExpression':'attribute_not_exists(pk)'}},
          {'Update':{'TableName':TABLE,'Key':row('minute-'+str(now//60)),
           'UpdateExpression':'SET #ttl = :ttl ADD hits :one',
           'ConditionExpression':'attribute_not_exists(hits) OR hits < :cap',
           'ExpressionAttributeNames':{'#ttl':'ttl'},
           'ExpressionAttributeValues':{':ttl':n(now+1800),':one':n(1),':cap':n(36)}}}
        ])
    except ddb.exceptions.TransactionCanceledException as e:
        for reason,code in zip(e.response.get('CancellationReasons',[]),(402,409,429)):
            if reason.get('Code')=='ConditionalCheckFailed':return code
        return 429
    return 200

def settle(uid,units):
    # Any unconfirmed upstream charge keeps its full reservation.
    if units==RESERVE:return
    ddb.transact_write_items(TransactItems=[
      {'Update':{'TableName':TABLE,'Key':row('budget'),'UpdateExpression':'ADD spent :delta',
                 'ExpressionAttributeValues':{':delta':n(units-RESERVE)}}},
      {'Update':{'TableName':TABLE,'Key':row(uid.hex()),'ConditionExpression':'units = :held',
                 'UpdateExpression':'SET units = :actual',
                 'ExpressionAttributeValues':{':actual':n(units),':held':n(RESERVE)}}}
    ])

END=int(dt.datetime.fromisoformat("2026-12-23T00:00:00+09:00").timestamp())

MODEL='gpt-4.1-mini-2025-04-14'
# 1 unit = $0.40 / 1,000,000. Count cached input at the higher, uncached rate.
LIMIT=25_000_000
RESERVE=1_047_576+4*2000
MAX_BYTES=2_000_000
CONTEXT=b'lumi-private-relay-v1'
def required(ok):
    if not ok:raise ValueError('invalid request')

def scope(payload):
    op=payload['op']
    data=payload['input']
    pics=payload['jpeg']
    required(type(pics) is list and isinstance(data,dict))
    required(len(json.dumps(data,ensure_ascii=False).encode())<=100000)
    schema=None
    temperature=0.1
    tokens=256
    if op=='scene_description':
        required(1<=len(pics)<=3)
        prompt,schema=SCENE_SYSTEM_PROMPT,SCENE_SCHEMA
    elif op=='pattern_observation':
        required(1<=len(pics)<=3)
        prompt,schema=OBSERVATION_SYSTEM_PROMPT,OBSERVATION_SCHEMA
    elif op=='skip_subtitle':
        required(not pics)
        prompt,schema=SUBTITLE_SYSTEM_PROMPT,SUBTITLE_SCHEMA
    elif op=='caption':
        required(len(pics)==1)
        prompt,tokens=CAPTION_PROMPT,128
        data={'detected_risk_types':[]}
    elif op=='chat_answer':
        required(not pics and isinstance(data.get('sources'),dict) and 1<=len(data['sources'])<=128)
        options=data.pop('available_evidence_search',None)
        required(options is None or (isinstance(options,dict) and len(options)<=128))
        required(all(len(k)<=200 for k in list(data['sources'])+list(options or {})))
        prompt,data,schema=chat_request(data,options)
        tokens,temperature=min(2000,CHAT_MAX_OUTPUT_TOKENS),0
        schema={**schema,'additionalProperties':False}
    else:raise ValueError('unsupported')
    content=[{'type':'input_text','text':json.dumps(data,ensure_ascii=False)}]
    for pic in pics:
        required(isinstance(pic,str) and len(pic)<580000)
        decoded=base64.b64decode(pic,validate=True)
        required(decoded.startswith(b'\xff\xd8\xff') and decoded.endswith(b'\xff\xd9'))
        content.append({'type':'input_image','image_url':'data:image/jpeg;base64,'+pic,'detail':'low'})
    body={'model':MODEL,'instructions':prompt,'input':[{'role':'user','content':content}],
          'temperature':temperature,'max_output_tokens':tokens,'store':False}
    if schema is not None:
        body['text']={'format':{'type':'json_schema','name':op,'schema':schema,'strict':True}}
    return body

def decode(raw):
    public=raw[:32]
    secret=PRIVATE.exchange(X25519PublicKey.from_public_bytes(public))
    key=HKDF(algorithm=hashes.SHA256(),length=32,salt=None,info=CONTEXT).derive(secret)
    box=AESGCM(key)
    data=json.loads(box.decrypt(raw[32:44],raw[44:],CONTEXT))
    required(hmac.compare_digest(data.pop('ticket'),TICKET))
    required(abs(int(time.time())-int(data.pop('time')))<=600)
    return data,box,hashlib.sha256(raw).digest()

def reply(code,body=b''):
    return {'statusCode':code,'isBase64Encoded':True,'body':base64.b64encode(body).decode(),
            'headers':{'cache-control':'no-store','content-type':'application/octet-stream'}}

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args):return None

def handler(event,context):
    if time.time()>=END:return reply(410)
    method=event.get('requestContext',{}).get('http',{}).get('method')
    if event.get('rawPath')=='/health' and method=='GET':return reply(200,b'lumi-relay-v1')
    if event.get('rawPath')!='/v1/lumi' or method!='POST':return reply(404)
    if event.get('headers',{}).get('content-type')!='application/octet-stream':return reply(415)
    if not event.get('isBase64Encoded'):return reply(400)
    if len(event.get('body') or '')>4*((MAX_BYTES+2)//3):return reply(413)
    try:
        raw=base64.b64decode(event['body'],validate=True)
        if len(raw)>MAX_BYTES:return reply(413)
        if len(raw)<60:return reply(403)
        load_secret()
        payload,box,uid=decode(raw)
    except Exception:return reply(403)
    try:
        body=scope(payload)
    except Exception:return reply(422)
    try:
        status=reserve(uid,payload['op'])
        if status!=200:return reply(status)
        req=urllib.request.Request('https://api.openai.com/v1/responses',
             data=json.dumps(body).encode(),headers={'Authorization':'Bearer '+API_KEY,'Content-Type':'application/json'})
        if time.time()>=END:
            settle(uid,0)
            return reply(410)
        try:
            with urllib.request.build_opener(NoRedirect()).open(req,timeout=45) as r:
                response=json.load(r)
        except urllib.error.HTTPError as e:
            if e.code in (400,401,403,404,429):settle(uid,0)
            return reply(429 if e.code==429 else 502)
        usage=response['usage']
        units=int(usage['input_tokens'])+4*int(usage['output_tokens'])
        required(0<units<=RESERVE)
        settle(uid,units)
        result={k:response.get(k) for k in ('status','output','usage','incomplete_details')}
        iv=os.urandom(12)
        return reply(200,iv+box.encrypt(iv,json.dumps(result,ensure_ascii=False).encode(),CONTEXT))
    except Exception:return reply(502)
