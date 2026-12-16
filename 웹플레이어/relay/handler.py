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
# A separate Lambda uses this setting. Requests cannot switch a private relay to demo mode.
PUBLIC_DEMO = os.getenv("LUMI_PUBLIC_DEMO") == "1"
PRIVATE = None
def load_secret():
    global PRIVATE,TICKET,API_KEY
    if PRIVATE is not None:
        return
    config=json.loads(ssm.get_parameter(Name=PARAM,WithDecryption=True)['Parameter']['Value'])
    TICKET=None if PUBLIC_DEMO else config['ticket']
    API_KEY=config['api']
    PRIVATE=X25519PrivateKey.from_private_bytes(bytes.fromhex(config['private']))

def n(x):
    return {'N':str(x)}

def row(key):
    return {'pk':{'S':key}}

def demo_limit(now, group, cap):
    """Leave capacity for the private player inside the existing shared quota."""
    if not PUBLIC_DEMO:
        return []
    return [{"Update": {
        "TableName": TABLE, "Key": row(f"demo-{group}-{now//60}"),
        "UpdateExpression": "SET #ttl = :ttl ADD hits :one",
        "ConditionExpression": "attribute_not_exists(hits) OR hits < :cap",
        "ExpressionAttributeNames": {"#ttl": "ttl"},
        "ExpressionAttributeValues": {":ttl": n(now+1800), ":one": n(1), ":cap": n(cap)}
    }}]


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
           'ExpressionAttributeValues':{':ttl':n(now+1800),':one':n(1),':cap':n(36)}}},
          *demo_limit(now, "ai", 24)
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
CONTEXT=b'lumi-public-demo-v1' if PUBLIC_DEMO else b'lumi-private-relay-v1'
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
        if set(data)=={"prompt_version","frames"}:
            prompt,schema=OBSERVATION_SYSTEM_PROMPT,OBSERVATION_SCHEMA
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
    if PUBLIC_DEMO:
        required(set(data) == {"op", "input", "time", "jpeg"})
    else:
        required(hmac.compare_digest(data.pop('ticket'),TICKET))
    required(abs(int(time.time())-int(data.pop('time')))<=600)
    return data,box,hashlib.sha256(raw).digest()

def reply(code,body=b''):
    return {'statusCode':code,'isBase64Encoded':True,'body':base64.b64encode(body).decode(),
            'headers':{'cache-control':'no-store','content-type':'application/octet-stream'}}

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args):return None

def knowledge(payload,box,uid):
    from botocore.config import Config
    data=payload.get('input')
    if (payload.get('jpeg')!=[] or not isinstance(data,dict) or set(data)!={'job_id','record','question'}
            or not isinstance(data.get('record'),dict) or not isinstance(data.get('question'),str)
            or len(data['question'])>600):
        return reply(422)
    encoded=json.dumps(data,ensure_ascii=False).encode()
    if len(encoded)>196608:return reply(413)
    now=int(time.time())
    if now>=END:return reply(410)
    try:
        ddb.transact_write_items(TransactItems=[
          {'Update':{'TableName':TABLE,'Key':row('budget'),'UpdateExpression':'ADD spent :zero',
             'ConditionExpression':'enabled = :yes','ExpressionAttributeValues':{':yes':{'BOOL':True},':zero':n(0)}}},
          {'Put':{'TableName':TABLE,'Item':{**row(uid.hex()),'units':n(0),'op':{'S':'knowledge'},'ttl':n(now+1800)},
                  'ConditionExpression':'attribute_not_exists(pk)'}},
          {'Update':{'TableName':TABLE,'Key':row('knowledge-minute-'+str(now//60)),
           'UpdateExpression':'SET #ttl = :ttl ADD hits :one',
           'ConditionExpression':'attribute_not_exists(hits) OR hits < :cap',
           'ExpressionAttributeNames':{'#ttl':'ttl'},
           'ExpressionAttributeValues':{':ttl':n(now+1800),':one':n(1),':cap':n(90)}}},
          *demo_limit(now, "knowledge", 60)
        ])
    except ddb.exceptions.TransactionCanceledException:
        return reply(429)
    client=boto3.client('lambda',config=Config(connect_timeout=3,read_timeout=43,retries={'max_attempts':0}))
    out=client.invoke(FunctionName='lumi-knowledge-20261222',Payload=encoded)
    result=json.load(out['Payload'])
    if out.get('FunctionError') or 'error' in result:return reply(502)
    if result.get('segment_id')!=(data['record'].get('segment') or {}).get('segment_id'):return reply(502)
    if time.time()>=END:return reply(410)
    iv=os.urandom(12)
    return reply(200,iv+box.encrypt(iv,json.dumps(result,ensure_ascii=False).encode(),CONTEXT))

def handler(event,context):
    if time.time()>=END:return reply(410)
    method=event.get('requestContext',{}).get('http',{}).get('method')
    if event.get('rawPath')=='/health' and method=='GET':return reply(200,b'lumi-relay-v1')
    path = "/v1/demo" if PUBLIC_DEMO else "/v1/lumi"
    if event.get("rawPath") != path or method != "POST":
        return reply(404)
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
        if isinstance(payload,dict) and payload.get('op')=='knowledge':
            try:return knowledge(payload,box,uid)
            except Exception:return reply(502)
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
