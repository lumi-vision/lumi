window.LUMI_LOCAL = true;
(() => {
const records={videos:[],models:[],jobs:[]};
const id=()=>crypto.randomUUID().replaceAll("-","");
const failure=message=>{throw Error(message);};
window.lumiLocal={
async api(path,options={}){
 const u=new URL(path,"https://lumi.local");
 if(u.pathname==="/api/config")return{inference_configured:false,subtitles_configured:false,video_limit_mb:300,model_limit_mb:1024};
 if(u.pathname==="/api/videos")return [...records.videos];
 const videoMatch=u.pathname.match(/^\/api\/videos\/([^/]+)$/);
 const bulk=u.pathname==="/api/videos/bulk-delete" && options.method==="POST";
 if(bulk || (videoMatch && options.method==="DELETE")){
  const ids=new Set(bulk ? JSON.parse(options.body) : [decodeURIComponent(videoMatch[1])]);
  const count=records.videos.length;
  if(records.jobs.some(job=>ids.has(job.video_id) && ["running","queued"].includes(job.status)))
   return failure("진행 중인 작업이 끝난 뒤 삭제해 주세요.");
  records.videos=records.videos.filter(video=>{
   if(!ids.has(video.id))return true;
   URL.revokeObjectURL(video.url);
   return false;
  });
  records.jobs=records.jobs.filter(job=>{
   if(!ids.has(job.video_id))return true;
   if(job.result?.url)URL.revokeObjectURL(job.result.url);
   return false;
  });
  return bulk ? {removed:count-records.videos.length} : {deleted:true};
 }
 const historyMatch=u.pathname.match(/^\/api\/videos\/([^/]+)\/history\/clear$/);
 if(historyMatch && options.method==="POST"){
  const ids=new Set(JSON.parse(options.body));
  const targets=records.jobs.filter(job=>job.video_id===historyMatch[1] && ids.has(job.id) &&
    !job.history_hidden && ["completed","failed","cancelled"].includes(job.status));
  for(const job of targets) job.history_hidden=true;
  return {removed:targets.length};
 }
 if(u.pathname==="/api/models")return [{id:"lumi-partial-b2",name:"루미 1.0",format:"b2",builtin:true,runnable:false}, {id:"lumi-partial-1-1",name:"루미 1.1",format:"b2",builtin:true,runnable:false}, {id:"lumi-grid-1-2",name:"루미 2.0",format:"b2",builtin:true,runnable:false}, {id:"reference-apple",name:"선행모델(APPLE)",format:"reference",builtin:true,runnable:false}, {id:"reference-dc",name:"선행모델(D&C)",format:"reference",builtin:true,runnable:false}, ...records.models];
 if(u.pathname==="/api/jobs"&&(!options.method||options.method==="GET"))return records.jobs.filter(j=>!u.searchParams.get("video_id")||j.video_id===u.searchParams.get("video_id"));
 return failure("모델 실행 서버를 연결해 주세요.");
},
async upload(path,file,fields={},progress=()=>{}){
 progress(100);
 const stamp=new Date().toISOString();
 if(path==="/api/videos"){const item={id:id(),name:file.name,extension:"."+file.name.split(".").pop().toLowerCase(),size:file.size,created_at:stamp,url:URL.createObjectURL(file)};records.videos.unshift(item);return item;}
 if(path==="/api/models"){const format=file.name.split(".").pop().toLowerCase();if(!["onnx","pt","pth","keras","h5"].includes(format))return failure("지원하지 않는 모델 파일입니다.");const item={id:id(),name:fields.name||file.name.replace(/\.[^.]+$/,""),filename:file.name,format,extension:"."+format,size:file.size,created_at:stamp,input_range:fields.input_range,runnable:false};records.models.unshift(item);return item;}
 const match=path.match(/^\/api\/videos\/([^/]+)\/subtitles$/);
 if(match){
  if(file.size>2097152)return failure("자막 파일은 2 MB 이하로 올려 주세요.");
  const text=(await file.text()).replace(/^\uFEFF/,"").replace(/\r\n?/g,"\n");
  const cues=[];for(const block of text.split(/\n\s*\n/)){const lines=block.trim().split("\n");const index=lines.findIndex((line,i)=>i<2&&line.includes("-->"));if(index<0)continue;const line=lines[index].replace(/(\d),(\d{3})/g,"$1.$2");if(!/\d{2}:\d{2}(?::\d{2})?\.\d{3}\s+-->\s+\d{2}:\d{2}(?::\d{2})?\.\d{3}/.test(line))return failure("자막 시간 형식을 확인해 주세요.");cues.push([line,...lines.slice(index+1)].join("\n"));}
  if(!records.videos.some(video=>video.id===match[1]))return failure("영상을 찾을 수 없습니다.");
  if(!cues.length)return failure("시간 정보가 있는 자막을 찾지 못했습니다.");
  const vtt="WEBVTT\n\n"+cues.join("\n\n")+"\n";
  const job={id:id(),video_id:match[1],model_id:null,kind:"subtitles",status:"completed",stage:"완료",created_at:stamp,result:{kind:"subtitles",url:URL.createObjectURL(new Blob([vtt],{type:"text/vtt"}))}};records.jobs.unshift(job);return job;
 }
 return failure("요청을 처리하지 못했습니다.");
}
};
})();