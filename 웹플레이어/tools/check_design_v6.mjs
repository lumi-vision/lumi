// Headless UI regression checks. All analysis/chat states are test fixtures,
// not model outputs. No server or user data is used.
import {spawn} from 'node:child_process';
import {mkdirSync, mkdtempSync, writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join, resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import assert from 'node:assert/strict';

const out = resolve(process.argv[2] || 'checks/design-v6');
mkdirSync(out, {recursive:true});
const port = 9600 + Math.floor(Math.random()*300);
const browser = spawn('C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe',
  ['--headless=new', '--disable-gpu', '--autoplay-policy=no-user-gesture-required',
   `--remote-debugging-port=${port}`, `--user-data-dir=${mkdtempSync(join(tmpdir(),'lumi-v6-'))}`, 'about:blank'],
  {stdio:'ignore', windowsHide:true});
const delay = ms => new Promise(r=>setTimeout(r,ms));
let ws, seq=0;
const pending=new Map(), errors=[], results=[];
async function send(method,params={}) {
  return new Promise((resolve,reject)=>{
    const id=++seq;
    const timer=setTimeout(()=>{pending.delete(id);reject(Error(`CDP timeout: ${method}`));},20000);
    pending.set(id,m=>{clearTimeout(timer);m.error?reject(Error(JSON.stringify(m.error))):resolve(m.result);});
    ws.send(JSON.stringify({id,method,params}));
  });
}
async function evaluate(expression) {
  const r=await send('Runtime.evaluate',{expression,awaitPromise:true,returnByValue:true});
  if(r.exceptionDetails)throw Error(r.exceptionDetails.exception?.description||r.exceptionDetails.text);
  return r.result.value;
}
async function until(expression) {
  for(let i=0;i<60;i++){if(await evaluate(expression))return;await delay(100);}
  throw Error(`Condition timed out: ${expression}`);
}
const loadVideo = `(async()=>{
  const c=document.createElement('canvas');c.width=640;c.height=360;
  const g=c.getContext('2d'), stream=c.captureStream(24), chunks=[];
  const recorder=new MediaRecorder(stream,{mimeType:'video/webm'});
  recorder.ondataavailable=e=>chunks.push(e.data);
  const done=new Promise(r=>recorder.onstop=r);
  recorder.start(); const start=performance.now();
  await new Promise(resolve=>{function draw(){
    const t=(performance.now()-start)/1000;
    g.fillStyle='#315368';g.fillRect(0,0,640,360);
    g.fillStyle='#e5ac63';g.fillRect(50+t*50,120,120,100);
    g.fillStyle='white';g.font='24px sans-serif';g.fillText('UI TEST FIXTURE',30,45);
    if(t<2.5)requestAnimationFrame(draw);else resolve();
  }draw();});
  recorder.stop();await done;stream.getTracks().forEach(t=>t.stop());
  const file=new File(chunks,'ui-test-fixture.webm',{type:'video/webm'});
  await sendVideo(file);
  return true;
})()`;
async function fixture() {
  await evaluate(loadVideo);
  await until('video.readyState>=2');
  // Recorded WebM lacks duration metadata: seek to the end to discover it.
  await evaluate('video.currentTime=1e9; true');
  await until('Number.isFinite(video.duration)&&video.duration>1.5');
  await evaluate('video.currentTime=0; true');
  await until('!video.seeking');
}
async function capture(name) {
  await evaluate('window.scrollTo(0,0); true');
  await delay(100);
  const shot=await send('Page.captureScreenshot',{format:'png',captureBeyondViewport:true});
  writeFileSync(join(out,name+'.png'),Buffer.from(shot.data,'base64'));
}
const cases=[
  {name:'desktop-light-empty',w:1440,h:1000},
  {name:'desktop-dark-empty',w:1440,h:1000,dark:true},
  {name:'mobile-light-empty',w:360,h:800},
  {name:'desktop-light-video',w:1440,h:1000,video:true},
  {name:'desktop-dark-video',w:1440,h:1000,video:true,dark:true},
  {name:'tablet-dark-video',w:820,h:1100,video:true,dark:true},
  {name:'boundary-880',w:880,h:900,video:true},
  {name:'boundary-881',w:881,h:900,video:true},
  {name:'boundary-1120',w:1120,h:900,video:true},
  {name:'mobile-sheet-toast',w:390,h:844,video:true,sheet:true},
  {name:'mobile-dark-toast',w:360,h:800,video:true,dark:true,toast:true},
  {name:'desktop-wide',w:1440,h:1000,video:true,wide:true},
  {name:'desktop-chat-pending',w:1440,h:1000,video:true,chat:true},
  {name:'mobile-risk',w:390,h:844,video:true,risk:true},
  {name:'desktop-compare-risk',w:1440,h:1000,video:true,risk:true,compare:true},
  {name:'mobile-dialog',w:390,h:844,dialog:true},
  {name:'desktop-drag-loaded',w:1440,h:1000,video:true,drag:true},
];
try {
  for(let i=0;i<60;i++){
    try{const pages=await(await fetch(`http://127.0.0.1:${port}/json/list`)).json();
      const page=pages.find(p=>p.type==='page');if(page){ws=new WebSocket(page.webSocketDebuggerUrl);break;}
    }catch{} await delay(100);
  }
  assert.ok(ws,'Headless Edge started');
  await new Promise(r=>ws.addEventListener('open',r));
  ws.addEventListener('message',e=>{const m=JSON.parse(e.data);
    if(m.id&&pending.has(m.id)){const cb=pending.get(m.id);pending.delete(m.id);cb(m);}
    if(m.method==='Runtime.exceptionThrown')errors.push(m.params.exceptionDetails);
    if(m.method==='Runtime.consoleAPICalled'&&m.params.type==='error')errors.push(m.params.args);
  });
  await send('Runtime.enable');await send('Page.enable');
  for(const c of cases){
    await send('Emulation.setDeviceMetricsOverride',{width:c.w,height:c.h,deviceScaleFactor:1,mobile:c.w<=600});
    await send('Emulation.setTouchEmulationEnabled',{enabled:c.w<=600});
    await send('Page.navigate',{url:pathToFileURL(resolve('LUMI-preview.html')).href});
    await until(`document.querySelector('.chatbot-panel')?.dataset.chat==='offline'`);
    await evaluate(`document.documentElement.dataset.theme=${JSON.stringify(c.dark?'dark':'light')}; true`);
    if(c.video)await fixture();
    await evaluate(`$('toasts').replaceChildren(); true`);
    const check=await evaluate(`(()=>{
      const box=document.querySelector('.chatbot-panel').getBoundingClientRect();
      const lib=$('library-section').getBoundingClientRect();
      return {height:box.height,chatAfterLibrary:box.top>=lib.bottom-1,
        current:document.querySelectorAll('#video-library [aria-current="true"]').length};
    })()`);
    assert.ok(check.height<260,`${c.name}: offline chatbot compact (${check.height})`);
    if(c.w<=880)assert.ok(check.chatAfterLibrary,`${c.name}: mobile chat follows library`);
    if(c.video)assert.equal(check.current,1,`${c.name}: current video indicated`);
    if(c.wide){
      await evaluate(`$('wide-view').click(); true`);
      assert.equal(await evaluate(`$('wide-view-label').textContent`),'기본 보기');
      assert.ok(await evaluate(`document.querySelector('.chatbot-panel').clientHeight<260`));
    }
    if(c.chat){
      const sizes=await evaluate(`(()=>{state.config.hazard_chat_configured=true;updateChatControls();
        const panel=document.querySelector('.chatbot-panel');const before=panel.clientHeight;
        selectedConversation().pending=true;updateChatControls();
        return [before,panel.clientHeight,panel.dataset.chat,$('chat-question').disabled];})()`);
      assert.equal(sizes[0],sizes[1],'Pending chat must not collapse');
      assert.equal(sizes[2],'online');assert.equal(sizes[3],true);
    }
    if(c.risk){
      await evaluate(`(()=>{state.jobs=[{id:'ui-fixture',kind:'analysis',status:'completed',model_id:state.modelId,
        video_id:state.current.id,analysis_mode:'verify',result:{kind:'regions',regions:[],
        danger_segments:[{start:.5,end:1.5,risk:'휘도 플래시 (UI 시험)',scene:'합성 UI 시험 영상'}],
        processed_danger_segments:[]}}];switchView(${JSON.stringify(c.compare?'compare':'original')});return true;})()`);
      if(c.compare)await until('compare.readyState>=2');
      await until(`!$('skip-action').hidden`);
      assert.ok(await evaluate(`document.querySelectorAll('.risk-timeline-mark').length>0`));
      await capture(c.name+'-before-skip');
      await evaluate(`$('skip-action').click(); true`);
      await until('!video.seeking');
      assert.ok(await evaluate('Math.abs(video.currentTime-1.5)<.05'),'Skip seeks to range end');
      assert.equal(await evaluate(`$('skip-caption').hidden`),false);
      if(c.compare)assert.ok(await evaluate('Math.abs(compare.currentTime-video.currentTime)<.15'));
    }
    if(c.sheet){
      await evaluate(`$('model-analysis-toggle').click(); toast('시트 안의 알림 표시 시험',true); true`);
      await delay(200);
      assert.equal(await evaluate(`$('toasts').parentElement.id`),'model-analysis-menu');
      assert.ok(await evaluate(`(()=>{const t=$('toasts').getBoundingClientRect(),m=$('model-analysis-menu').getBoundingClientRect();return t.top>=m.top&&t.bottom<=m.bottom;})()`));
    }
    if(c.toast){
      await evaluate(`toast('영상 선택 완료 · UI 시험'); true`);
      assert.ok(await evaluate(`$('toasts').getBoundingClientRect().top>$('stage').getBoundingClientRect().bottom`),'Toast clear of picture');
    }
    if(c.dialog){
      await evaluate(`$('connection-status').click(); toast('모델 대화상자 알림 시험',true); true`);
      assert.ok(await evaluate(`$('toasts').closest('dialog')?.open`));
    }
    if(c.drag){
      assert.deepEqual(await evaluate(`(()=>{const dt=new DataTransfer();dt.items.add(new File(['x'],'test.webm'));
        const fire=(target,type)=>target.dispatchEvent(new DragEvent(type,{bubbles:true,cancelable:true,dataTransfer:dt}));
        fire($('stage'),'dragenter');fire(video,'dragenter');fire(video,'dragleave');
        const nested=$('stage').classList.contains('dragover');fire($('stage'),'dragleave');
        const cleared=!$('stage').classList.contains('dragover');fire($('stage'),'dragenter');
        const prevented=!fire(document.body,'dragover');return [nested,cleared,prevented];})()`),[true,true,true]);
    }
    if(c.name==='desktop-dark-video'){
      await evaluate(`$('mute').click(); true`);
      assert.equal(await evaluate(`Number($('volume').value)`),0);
      await evaluate(`$('mute').click(); $('volume').focus(); true`);
      await send('Input.dispatchKeyEvent',{type:'keyDown',key:'ArrowLeft',code:'ArrowLeft',windowsVirtualKeyCode:37});
      await send('Input.dispatchKeyEvent',{type:'keyUp',key:'ArrowLeft',code:'ArrowLeft',windowsVirtualKeyCode:37});
      assert.ok(await evaluate('video.volume<.8'),'Keyboard adjusts volume');
      assert.ok(await evaluate(`$('volume').matches(':focus-visible')`));
    }
    const overflow=await evaluate('document.documentElement.scrollWidth-innerWidth');
    assert.ok(overflow<=1,`${c.name}: horizontal overflow ${overflow}`);
    await capture(c.name);
    if(c.sheet){
      await evaluate(`$('model-analysis-menu').hidePopover(); true`);await delay(100);
      assert.equal(await evaluate(`$('toasts').parentElement.tagName`),'BODY');
    }
    results.push({name:c.name,passed:true,offlineHeight:check.height,overflow});
    console.log('PASS '+c.name);
  }
  assert.equal(errors.length,0,'No browser console errors');
} catch(e){results.push({passed:false,error:e.stack});console.error(e);process.exitCode=1;
} finally {
  writeFileSync(join(out,'results.json'),JSON.stringify({fixtureNotice:'Synthetic UI-only media, analysis and chat state. No inference was run.',results,errors},null,2));
  ws?.close();browser.kill();
}
