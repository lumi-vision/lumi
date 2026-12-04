"use strict";
const $ = (id) => document.getElementById(id);
const video = $("video"), compare = $("compare-video");
const stageShell = $("stage-shell"), transport = $("transport");
const menuToggles = transport.querySelectorAll("button[popovertarget]");
function positionPlaybackMenu() {
  for (const toggle of menuToggles) {
    const menu = toggle.popoverTargetElement;
    if (!menu.matches(":popover-open")) continue;
    const anchor = toggle.getBoundingClientRect();
    const {width, height} = menu.getBoundingClientRect();
    menu.style.left = Math.max(8, Math.min(anchor.right - width, innerWidth - width - 8)) + "px";
    menu.style.top = Math.max(8, Math.min(anchor.top - height - 6, innerHeight - height - 8)) + "px";
  }
}
const menuObserver = new ResizeObserver(positionPlaybackMenu);
for (const toggle of menuToggles) {
  toggle.popoverTargetElement.addEventListener("toggle", positionPlaybackMenu);
  menuObserver.observe(toggle.popoverTargetElement);
}
window.addEventListener("resize", positionPlaybackMenu);
window.addEventListener("scroll", positionPlaybackMenu, {passive: true});

const state = {videos:[],models:[],jobs:[],config:{},current:null,modelId:"",analysisMode:"verify",view:"original",uploading:false,polling:false,version:0,hazardSelection:new Map(),deletingVideos:new Set()};
const dangerSkip = createDangerSkip(
  video, compare, $("skip-caption"), $("skip-action"), {
    riskLabel: $("skip-warning-risk"), timeLabel: $("skip-warning-time"),
    isCompare: () => state.view === "compare",
  },
);
const riskTimeline = createRiskTimeline(video, $("seek-wrap"), $("seek"), $("risk-timeline"),
                                       $("risk-timeline-status"), $("risk-timeline-tooltip"), formatTime, selectRiskMarker);
const icon = (name) => '<svg aria-hidden="true"><use href="#i-'+name+'"/></svg>';
function el(tag,cls,text){const e=document.createElement(tag);if(cls)e.className=cls;if(text!==undefined)e.textContent=text;return e;}
// Keep notifications in the open top-layer surface, where they take up space
// instead of covering the player or disappearing behind a modal.
function syncToastHost() {
  const host = document.querySelector("dialog[open] form") ||
    document.querySelector(".playback-settings:popover-open") || document.body;
  const stack = $("toasts");
  if (stack.parentElement !== host) {
    if (host === document.body) host.append(stack);
    else host.prepend(stack);
  }
}
for (const surface of document.querySelectorAll("dialog, .playback-settings")) {
  surface.addEventListener("toggle", syncToastHost);
  surface.addEventListener("close", syncToastHost);
}
function toast(message,error=false){syncToastHost();const t=el("div","toast"+(error?" error":""),message);if(!error)$("toasts").querySelectorAll(".toast:not(.error)").forEach(previous=>previous.remove());$("toasts").append(t);setTimeout(()=>t.remove(),error?6000:2500);}
function formatTime(t){if(!Number.isFinite(t))return"00:00";const s=Math.max(0,Math.floor(t));return(s>=3600?String(Math.floor(s/3600)).padStart(2,"0")+":":"")+String(Math.floor(s%3600/60)).padStart(2,"0")+":"+String(s%60).padStart(2,"0");}
function bytes(n){return n>=1048576?(n/1048576).toFixed(1)+" MB":Math.max(1,Math.round(n/1024))+" KB";}
async function api(path,options={}){if(window.LUMI_LOCAL)return window.lumiLocal.api(path,options);const r=await fetch(path,options);let body;try{body=await r.json();}catch{throw Error("서버 응답을 확인할 수 없습니다.");}if(!r.ok)throw Error(typeof body.detail==="string"?body.detail:"요청을 처리하지 못했습니다.");return body;}
function upload(path,file,fields={},progress=()=>{}){if(window.LUMI_LOCAL)return window.lumiLocal.upload(path,file,fields,progress);return new Promise((resolve,reject)=>{const req=new XMLHttpRequest();req.open("POST",path);req.timeout=20*60*1000;const form=new FormData();form.append("file",file);Object.entries(fields).forEach(([k,v])=>form.append(k,v));req.upload.onprogress=e=>{if(e.lengthComputable)progress(Math.round(e.loaded/e.total*100));};req.onerror=()=>reject(Error("파일 전송이 중단되었습니다."));req.ontimeout=()=>reject(Error("업로드 시간이 초과되었습니다."));req.onload=()=>{try{const result=JSON.parse(req.responseText);if(req.status>=200&&req.status<300)resolve(result);else reject(Error(typeof result.detail==="string"?result.detail:"파일을 저장하지 못했습니다."));}catch{reject(Error("서버 응답을 확인할 수 없습니다."));}};req.send(form);});}
function modelDetails(model){
  if (model.id === "reference-apple") return "화면 전체 밝기·대비 보정";
  if (model.id === "reference-dc") return "일반·적색·혼합 점멸 보정";
  if (model.id === "lumi-grid-1-2") return "8유형 격자 판정 · 패턴 영역 흐림 보정 · CUDA GPU 필요";
  if (model.id === "lumi-partial-1-1") return "8유형 검출 · 부분 감광 및 추가 보정";
  if (model.format === "b2") return "7유형 검출 · 부분 감광";
  return model.builtin ? "프레임별 영역 보정" : model.format.toUpperCase()+" · "+bytes(model.size);
}
function chosenModel(){return state.models.find(m=>m.id===state.modelId);}
function supportsAnalysisModes(model = chosenModel()) {
  return Boolean(state.config.lumi_analysis_modes) && ["b2", "reference"].includes(model?.format);
}
function analysisMode() {
  return supportsAnalysisModes() ? state.analysisMode : "verify";
}
function jobAnalysisMode(job) {
  return job?.analysis_mode || "verify";
}
function setAnalysisMode(mode) {
  state.analysisMode = mode;
  try { localStorage.setItem("lumi-analysis-mode", mode); } catch {}
}
function supportedHazardTypes(model = chosenModel()) {
  return state.config.lumi_hazard_types?.[model?.id] || [];
}
function selectedHazardTypes(model = chosenModel()) {
  const supported = supportedHazardTypes(model);
  const choice = state.hazardSelection.get(model?.id);
  return choice ? supported.filter(type => choice.has(type)) : supported;
}
function matchesHazardScope(job, model = chosenModel()) {
  const current = selectedHazardTypes(model);
  const recorded = job.hazard_types || supportedHazardTypes(model);
  return current.length === recorded.length && recorded.every(type => current.includes(type));
}
function chosenJob() {
  return state.jobs.find(job => job.kind === "analysis" && job.status === "completed" &&
    job.model_id === state.modelId && job.video_id === state.current?.id &&
    jobAnalysisMode(job) === analysisMode() && matchesHazardScope(job));
}
function chosenResult(){return chosenJob()?.result;}
function resultVideoUrl(result) {
  return result?.verified_strengths?.[0]?.url || result?.url;
}
function canShowResult(result) {
  return result?.kind === "regions" || (result?.kind === "video" && Boolean(resultVideoUrl(result)));
}
function updateResultStatus(result) {
  const status = $("result-status"), job = chosenJob();
  const types = job?.hazard_types || [];
  const scope = types.length === 1 ? types[0] : types.length ? "선택 " + types.length + "유형" : "";
  let message = "";
  if (result?.kind === "detection") {
    const outcome = jobAnalysisMode(job) === "detect" ? "원본 검사 완료" : "재검사를 통과한 보정본 없음";
    message = scope ? scope + " · " + outcome : outcome;
  } else if (result?.kind === "video" && chosenModel()?.format === "reference") {
    message = [scope, "보정본 재검사 통과"].filter(Boolean).join(" · ");
  } else if (result?.kind === "video") {
    const choice = result.verified_strengths?.[0];
    const parts = [scope, choice ? "재검사 통과" : "보정본 준비됨"];
    if (choice) {
      parts.push("기본 감광 " + choice.reduction_percent + "%");
      const effects = {red_chroma: "적색 채도 보정", temporal: "밝기 변화 완화", pattern: "패턴 흐림"};
      for (const effect of choice.corrections || []) {
        if (effects[effect]) parts.push(effects[effect]);
      }
    }
    message = parts.filter(Boolean).join(" · ");
  }
  if (status.textContent !== message) status.textContent = message;
  status.title = types.join(" · ");
  status.hidden = !message;
}

const hazardOptions = $("analysis-hazard-options");
const allHazards = $("analysis-hazards-all");

function updateHazardOptions(model) {
  const types = supportedHazardTypes(model);
  const selected = selectedHazardTypes(model);
  $("analysis-hazards").hidden = !types.length;
  if (hazardOptions.dataset.modelId !== (model?.id || "")) {
    hazardOptions.dataset.modelId = model?.id || "";
    hazardOptions.replaceChildren();
    for (const type of types) {
      const label = el("label", "analysis-hazard-option");
      const input = el("input");
      input.name = "analysis-hazard";
      input.type = "checkbox";
      input.value = type;
      label.append(input, type);
      hazardOptions.append(label);
    }
  }
  allHazards.checked = types.length > 0 && types.length === selected.length;
  allHazards.indeterminate = selected.length > 0 && selected.length < types.length;
  allHazards.disabled = !model?.runnable;
  for (const input of hazardOptions.querySelectorAll("input")) {
    input.checked = selected.includes(input.value);
    input.disabled = !model?.runnable;
  }
}

allHazards.addEventListener("change", () => {
  state.hazardSelection.set(state.modelId, new Set(allHazards.checked ? supportedHazardTypes() : []));
  switchView("original");
});
hazardOptions.addEventListener("change", ({target}) => {
  if (target.name !== "analysis-hazard") return;
  const choice = new Set(selectedHazardTypes());
  if (target.checked) choice.add(target.value);
  else choice.delete(target.value);
  state.hazardSelection.set(state.modelId, choice);
  switchView("original");
});

function dangerInfoForView(result, view, model) {
  if (!result) return {};
  const original = result.danger_segments;
  const processed = result.processed_danger_segments;
  const prefix = ["b2", "reference"].includes(model?.format) ? (model.id === "lumi-partial-b2" ? "B2" : model.name) + " " : "";
  const originalLabel = prefix + "원본";
  const processedLabel = prefix ? prefix + "보정본" : "처리 결과";
  if (view === "result") {
    return {segments: processed, label: Array.isArray(processed) ? processedLabel : processedLabel + " 위험 구간 정보 없음"};
  }
  if (view === "compare") {
    const segments = [
      ...(original || []).map(segment => ({...segment, risk: "원본 " + segment.risk, view: "original"})),
      ...(processed || []).map(segment => ({...segment, risk: "보정본 " + segment.risk, view: "result"})),
    ];
    if (!Array.isArray(original) && !Array.isArray(processed)) return {label: "비교 보기 위험 구간 정보 없음"};
    return {segments, label: Array.isArray(processed) ? "비교 보기" : "비교 보기 · 원본"};
  }
  return {segments: original, label: Array.isArray(original) ? originalLabel : ""};
}
function renderSeekCurve() {
  const graph = $("seek-risk-curve");
  const result = chosenResult();
  // In compare view the main timeline belongs to the original video.
  const curve = state.view === "result" ? (result?.processed_risk_curve || result?.verified_strengths?.[0]?.risk_curve) : result?.risk_curve;
  const duration = video.duration;
  if (!curve?.length || !(duration > 0) || !Number.isFinite(duration)) {
    graph.setAttribute("hidden", "");
    return;
  }
  const modelId = chosenModel()?.id;
  const title = modelId === "reference-dc" ? "점멸 검출 여부" :
                modelId === "reference-apple" ? "APPLE 시각적 불편 점수 (0–100)" : "종합 위험도 (0–100)";
  graph.querySelector("title").textContent = title;
  graph.setAttribute("aria-label", title);
  const coords = curve.map(([time, score]) => [
    Math.max(0, Math.min(1000, 1000 * time / duration)).toFixed(2),
    (39 - 38 * score / 100).toFixed(2)
  ]);
  const line = "M" + coords.join(" L");
  graph.querySelector(".curve-line").setAttribute("d", line);
  graph.querySelector(".curve-fill").setAttribute("d", line + " V40 H" + coords[0][0] + " Z");
  graph.removeAttribute("hidden");
}
video.addEventListener("durationchange", renderSeekCurve);

function updateDangerControls(result, model) {
  const {segments, label} = dangerInfoForView(result, state.view, model);
  const scope = [chosenJob()?.id, state.view].join(":");
  dangerSkip.setSegments(segments, scope);
  riskTimeline.setSegments(segments, label);
  renderSeekCurve();
}
const chat = {
  log: $("chat-log"), intro: $("chat-intro"), form: $("chat-form"),
  question: $("chat-question"), send: $("chat-send"),
  status: $("chat-status"),
  conversations: new Map(), active: null,
};

function selectedConversation() {
  const id = state.current?.id ?? null;
  if (!chat.conversations.has(id)) {
    chat.conversations.set(id, {
      turns: [], draft: "", draftContext: null, topics: new Map(), pending: false,
    });
  }
  return chat.conversations.get(id);
}

function selectRiskMarker(range, position) {
  dangerSkip.selectRange(range);
  if (!state.current || !state.config.hazard_chat_configured) return;

  const active = range.entries.filter(entry => entry.start <= position && position < entry.end);
  const view = state.view === "compare"
    ? (active.some(entry => entry.view === "original") ? "original" : "result")
    : state.view;
  const entries = active.filter(entry => !entry.view || entry.view === view);
  if (!entries.length) return;

  const start = Math.max(...entries.map(entry => entry.start));
  const end = Math.min(video.duration, ...entries.map(entry => entry.end));
  const risks = [...new Set(entries.map(entry =>
    entry.view ? entry.risk.replace(/^(원본|보정본) /u, "") : entry.risk
  ))];
  const names = risks.slice(0, 5).join(" · ") + (risks.length > 5 ? " 등" : "");
  const viewLabel = view === "result" ? "보정본" : "원본";
  const conversation = selectedConversation();
  conversation.draft = viewLabel + " " + start.toFixed(2) + "–" + end.toFixed(2) +
    "초에서 ‘" + names + "’ 판정이 나온 이유는 무엇인가요? 검출 근거를 알려주세요.";
  chat.question.value = conversation.draft;
  conversation.draftContext = {
    videoId: state.current.id, videoName: state.current.name, modelId: state.modelId,
    position, view, jobId: chosenJob()?.id,
  };
  updateChatControls();
  if (!chat.question.disabled) chat.question.focus();
}

function updateChatControls() {
  const conversation = selectedConversation();
  if (conversation.draftContext && conversation.draftContext.modelId !== state.modelId) {
    conversation.draftContext = null;
    conversation.draft = "";
    chat.question.value = "";
  }
  const configured = Boolean(state.config.hazard_chat_configured);
  const enabled = configured && !conversation.pending;
  chat.form.closest(".chatbot-panel").dataset.chat = configured ? "online" : "offline";
  if (chat.active !== conversation) {
    chat.active?.finishReply?.();
    chat.active = conversation;
    chat.question.value = conversation.draft;
    chat.log.replaceChildren(chat.intro, ...conversation.turns);
    chat.log.scrollTop = chat.log.scrollHeight;
  }
  chat.intro.hidden = !configured || Boolean(conversation.turns.length);
  chat.question.disabled = !enabled;
  chat.send.disabled = !enabled || !conversation.draft.trim();
  chat.status.textContent = !configured
    ? "모델 연결 후 질문할 수 있어요."
    : conversation.finishReply ? "답변을 표시하고 있어요."
    : conversation.pending ? "근거를 찾고 있어요." : "";
}

function appendChatTurn(conversation, turn, follow = true) {
  conversation.turns.push(turn);
  if (chat.active !== conversation) return;
  chat.intro.hidden = true;
  chat.log.append(turn);
  if (follow) chat.log.scrollTop = chat.log.scrollHeight;
}

function chatReply(response) {
  const reply = el("div", "chat-turn chat-reply");
  reply.append(el("p", "", response.text));
  const sources = el("ul");
  sources.setAttribute("aria-label", "참고 자료");
  for (const source of response.sources || []) {
    let url;
    try {
      url = source.url?.startsWith("/api/reference-papers/") ? new URL(source.url, location.origin) : new URL(source.url);
    } catch { continue; }
    if (!["https:", "http:"].includes(url.protocol)) continue;
    const link = el("a", "", source.title);
    link.href = url.href;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    const item = el("li");
    item.append(link);
    if (Number.isInteger(source.page) && source.page > 0) {
      const details = ["PDF " + source.page + "쪽"];
      if (source.printed_page && source.printed_page !== String(source.page)) {
        details.push("인쇄 " + source.printed_page + "쪽");
      }
      if (source.section) details.push(source.section);
      item.append(el("small", "chat-source-page", details.join(" · ")));
    }
    sources.append(item);
  }
  if (sources.childElementCount) {
    reply.append(el("p", "chat-sources-title", "참고 자료"), sources);
  }
  return reply;
}

function followingChat() {
  return chat.log.scrollHeight - chat.log.clientHeight - chat.log.scrollTop < 36;
}

async function displayChatReply(conversation, response) {
  const reply = chatReply(response);
  const body = reply.firstElementChild;
  const answer = body.textContent;
  if (!answer || conversation !== chat.active || document.hidden ||
      window.matchMedia("(prefers-reduced-motion: reduce)").matches || !globalThis.Intl?.Segmenter) {
    appendChatTurn(conversation, reply, followingChat());
    return;
  }

  const segments = Array.from(new Intl.Segmenter("ko", {granularity: "grapheme"}).segment(answer),
    unit => unit.segment);
  const references = Array.from(reply.children).slice(1);
  references.forEach(node => node.remove());
  const text = document.createTextNode("");
  body.replaceChildren(text);
  reply.setAttribute("aria-busy", "true");
  reply.setAttribute("aria-atomic", "true");
  appendChatTurn(conversation, reply, followingChat());

  await new Promise(resolve => {
    const started = performance.now();
    const interval = Math.min(24, 9000 / segments.length);
    let visible = 0, timer;
    function finish() {
      cancelAnimationFrame(timer);
      document.removeEventListener("visibilitychange", visibilityChanged);
      const follow = conversation === chat.active && followingChat();
      if (visible < segments.length) text.appendData(segments.slice(visible).join(""));
      reply.append(...references);
      reply.setAttribute("aria-busy", "false");
      if (follow) chat.log.scrollTop = chat.log.scrollHeight;
      conversation.finishReply = null;
      resolve();
    }
    function visibilityChanged() {
      if (document.hidden) finish();
    }
    function tick(now) {
      const next = Math.min(segments.length, 1 + Math.floor((now - started) / interval));
      if (next >= segments.length) return finish();
      if (next > visible) {
        const follow = followingChat();
        text.appendData(segments.slice(visible, next).join(""));
        visible = next;
        if (follow) chat.log.scrollTop = chat.log.scrollHeight;
      }
      timer = requestAnimationFrame(tick);
    }
    conversation.finishReply = finish;
    updateChatControls();
    document.addEventListener("visibilitychange", visibilityChanged);
    tick(started);
  });
}

async function sendChat(conversation, question, context) {
  const modelId = context?.modelId || state.modelId || null;
  const payload = {
    question, video_id: state.current?.id ?? null, model_id: modelId,
    previous_topic: conversation.topics.get(modelId) ?? null,
  };
  let label = question;
  if (context) {
    Object.assign(payload, {
      video_id: context.videoId, model_id: context.modelId || null,
      at_seconds: context.position, view: context.view, analysis_job_id: context.jobId ?? null,
    });
    const view = context.view === "result" ? "보정본" : "원본";
    label += "\n" + context.videoName + " · " + view + " " + formatTime(context.position);
  }
  appendChatTurn(conversation, el("p", "chat-turn chat-question", label));
  conversation.pending = true;
  updateChatControls();

  try {
    const response = await api("/api/hazard-chat", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify(payload),
    });
    if (response.topic) conversation.topics.set(modelId, response.topic);
    else conversation.topics.delete(modelId);
    await displayChatReply(conversation, response);
  } catch (error) {
    appendChatTurn(conversation, chatReply({text: error.message}));
    if (!conversation.draft) {
      conversation.draft = question;
      conversation.draftContext = context;
      if (chat.active === conversation) chat.question.value = question;
    }
  } finally {
    conversation.pending = false;
    if (chat.active === conversation) updateChatControls();
  }
}

chat.question.addEventListener("input", () => {
  const conversation = selectedConversation();
  conversation.draft = chat.question.value;
  if (!conversation.draft.trim()) conversation.draftContext = null;
  updateChatControls();
});

chat.form.onsubmit = (event) => {
  event.preventDefault();
  const conversation = selectedConversation();
  if (chat.send.disabled) return;
  const question = conversation.draft.trim();
  let context = conversation.draftContext;
  if (!context && /(?:이|현재|지금)\s*(?:장면|구간|부분)/u.test(question)) {
    if (!state.current) {
      chat.status.textContent = "먼저 영상을 선택해 주세요.";
      return;
    }
    context = {
      videoId: state.current.id, videoName: state.current.name, modelId: state.modelId,
      position: video.currentTime, view: state.view, jobId: chosenJob()?.id,
    };
  }
  chat.question.value = conversation.draft = "";
  conversation.draftContext = null;
  void sendChat(conversation, question, context);
};

function currentJobs(){return state.jobs.filter(j=>j.video_id===state.current?.id);}
function updateControls(){
  updateChatControls();
  const model = chosenModel(), result = chosenResult(), has = Boolean(state.current);
  const mode = analysisMode();
  const choices = $("analysis-mode");
  choices.hidden = !supportsAnalysisModes(model);
  choices.disabled = !model?.runnable;
  for (const choice of choices.querySelectorAll("input")) choice.checked = choice.value === mode;
  const active = currentJobs().some(job => job.kind === "analysis" && job.model_id === state.modelId &&
    jobAnalysisMode(job) === mode && matchesHazardScope(job, model) && ["queued", "running"].includes(job.status));
  const needsHazards = supportedHazardTypes(model).length > 0 && selectedHazardTypes(model).length === 0;
  updateHazardOptions(model);
  updateResultStatus(result);
  $("analyze").disabled=!has||!model?.runnable||active||state.uploading||needsHazards;$("analyze").textContent=active?"분석 중":"분석 시작";$("analyze").title=!model?"모델을 추가해 주세요":!model.runnable?"모델 실행 연결이 필요합니다":needsHazards?"검사할 위험 유형을 선택해 주세요.":"";{const hint=$("analyze-hint");hint.textContent=!has?"영상을 불러오면 분석할 수 있습니다.":$("analyze").title;hint.hidden=!hint.textContent||active;}for(const b of document.querySelectorAll("[data-size]"))b.disabled=!has;$("model-format").textContent=model?modelDetails(model):"선택된 모델 없음";$("model-state").textContent=model?(model.runnable?"연결 설정됨":"연결 대기"):"미선택";$("model-state").classList.toggle("ready",Boolean(model?.runnable));document.querySelectorAll("[data-view]").forEach(b=>{b.disabled=b.dataset.view!=="original"&&!canShowResult(result);b.classList.toggle("selected",b.dataset.view===state.view);b.setAttribute("aria-pressed",String(b.dataset.view===state.view));});updateDangerControls(result, model);const downloadUrl=resultVideoUrl(result);$("download-result").hidden=!downloadUrl;if(downloadUrl){$("download-result").href=downloadUrl;$("download-result").download=(model?.name||"lumi")+"-result.mp4";}}
function isSelectableModel(model) {
  return model && model.id !== "reference-apple" && model.id !== "reference-dc";
}

function renderModels() {
  const models = state.models.filter(isSelectableModel);
  const select = $("model-select");
  select.disabled = !models.length;
  select.replaceChildren();
  if (models.length) {
    for (const model of models) select.append(new Option(model.name, model.id));
    if (!models.some(model => model.id === state.modelId)) state.modelId = models[0].id;
    select.value = state.modelId;
  } else {
    select.append(new Option("모델을 추가해 주세요", ""));
    state.modelId = "";
  }
  $("model-count").textContent = models.length;
  const list = $("model-list");
  list.replaceChildren();
  for (const model of models) {
    const row = el("div", "model-row");
    const symbol = el("span");
    symbol.innerHTML = icon("layers");
    const info = el("div", "model-row-info");
    info.append(el("strong", "", model.name), el("small", "", modelDetails(model)));
    const selected = model.id === state.modelId;
    const choose = el("button", "", selected ? "선택됨" : "선택");
    choose.type = "button";
    choose.onclick = () => {
      state.modelId = model.id;
      select.value = model.id;
      $("model-dialog").close();
      switchView("original");
      renderModels();
    };
    row.classList.toggle("chosen", selected);
    choose.setAttribute("aria-pressed", String(selected));
    row.append(symbol, info, choose);
    list.append(row);
  }
  updateControls();
}
function libraryTile(item){const current=state.current?.id===item.id;const button=el("button","video-tile"+(current?" current":""));button.type="button";button.setAttribute("aria-label",item.name+(current?" · 현재 영상":" 재생"));if(current)button.setAttribute("aria-current","true");const cover=el("div","tile-cover");const thumb=el("video");thumb.src=item.url+"#t=0.2";thumb.muted=true;thumb.preload="metadata";thumb.playsInline=true;cover.append(thumb);if(current)cover.append(el("span","tile-badge","현재 영상"));const info=el("div","tile-info");info.append(el("strong","tile-title",item.name),el("small","",bytes(item.size)+" · "+new Date(item.created_at).toLocaleDateString("ko-KR")));button.append(cover,info);button.onclick=()=>selectVideo(item);
  const entry=el("div","video-entry");
  const remove=el("button","icon-button video-delete");
  remove.innerHTML=icon("trash");
  remove.title="영상 삭제";
  remove.type="button";
  remove.setAttribute("aria-label",item.name+" 삭제");
  remove.disabled=state.deletingVideos.has(item.id);
  remove.onclick=()=>deleteVideos([item]);
  entry.append(button,remove);
  return entry;}
function clearSelectedVideo() {
  state.version++;
  state.current = null;
  state.jobs = [];
  state.view = "original";
  dangerSkip.reset();
  riskTimeline.setSegments();
  for (const media of [video, compare]) {
    media.pause();
    media.removeAttribute("src");
    media.load();
  }
  document.body.classList.remove("has-video");
  stageShell.classList.remove("is-playing");
  $("stage").classList.remove("compare-mode");
  $("dropzone").hidden = false;
  $("main-pane").hidden = true;
  $("compare-pane").hidden = true;
  $("active-filename").textContent = "새로운 영상";
  $("active-filename").removeAttribute("title");
  $("resolution").textContent = "대기";
  $("current-time").textContent = "00:00";
  $("duration").textContent = "00:00";
  $("seek").value = 0;
  $("seek").style.removeProperty("background");
  $("main-mask").replaceChildren();
  $("compare-mask").replaceChildren();
  for (const id of ["play", "mute", "volume", "seek", "speed", "fullscreen"]) $(id).disabled = true;
  try { localStorage.removeItem("lumi-video"); } catch {}
  renderJobs();
  updateControls();
}

$("delete-library").onclick = () => deleteVideos([...state.videos], true);

async function deleteVideos(items, bulk = false) {
  if (!items.length || items.some(item => state.deletingVideos.has(item.id))) return;
  const ids = new Set(items.map(item => item.id));
  const target = bulk ? "보관함의 영상 " + ids.size + "개를 모두" : "“" + items[0].name + "” 영상을";
  if (!window.confirm(target + " 삭제할까요? 연결된 보정본, 자막, 처리 내역도 함께 삭제되며 복구할 수 없습니다.")) return;
  for (const id of ids) state.deletingVideos.add(id);
  if (ids.has(state.current?.id)) {
    video.pause();
    compare.pause();
  }
  renderLibrary();
  try {
    if (bulk) {
      await api("/api/videos/bulk-delete", {
        method: "POST", headers: {"Content-Type":"application/json"}, body: JSON.stringify([...ids])
      });
    } else {
      await api("/api/videos/" + encodeURIComponent(items[0].id), {method:"DELETE"});
    }
    state.videos = state.videos.filter(item => !ids.has(item.id));
    for (const id of ids) chat.conversations.delete(id);
    if (ids.has(state.current?.id)) clearSelectedVideo();
    toast(bulk ? "선택한 영상이 모두 삭제되었습니다." : "영상이 삭제되었습니다.");
  } catch (error) {
    toast(error.message, true);
  } finally {
    for (const id of ids) state.deletingVideos.delete(id);
    renderLibrary();
  }
}

function renderLibrary(){
  $("delete-library").disabled = !state.videos.length || state.deletingVideos.size > 0;
  const recent=$("video-library"),all=$("full-library-grid");recent.replaceChildren();all.replaceChildren();if(!state.videos.length){for(const target of[recent,all]){const empty=el("div","library-empty");empty.innerHTML=icon("folder");empty.append(el("span","","추가한 영상이 여기에 표시됩니다"));target.append(empty);}}else{state.videos.slice(0,3).forEach(v=>recent.append(libraryTile(v)));state.videos.forEach(v=>all.append(libraryTile(v)));}$("video-count").textContent=state.videos.length;$("library-count").textContent=state.videos.length;$("full-library-count").textContent=state.videos.length+"개";}
function showPage(page){for(const name of["player","library"]){const link=$("nav-"+name);if(name===page)link.setAttribute("aria-current","page");else link.removeAttribute("aria-current");}const library=page==="library";$("player-view").hidden=library;$("full-library").hidden=!library;$("nav-player").classList.toggle("active",!library);$("nav-library").classList.toggle("active",library);$("page-title").textContent=library?"영상 보관함":"플레이어";}
async function selectVideo(item){if(state.deletingVideos.has(item.id))return;state.version++;dangerSkip.reset();riskTimeline.setSegments();state.current=item;state.jobs=[];state.view="original";video.pause();compare.pause();for(const id of["play","mute","volume","seek","speed","fullscreen"])$(id).disabled=true;$("resolution").textContent="불러오는 중";video.src=item.url;compare.removeAttribute("src");$("dropzone").hidden=true;$("main-pane").hidden=false;$("compare-pane").hidden=true;$("main-label").textContent="원본";$("stage").classList.remove("compare-mode");document.body.classList.add("has-video");$("active-filename").textContent=item.name;$("active-filename").title=item.name;$("current-time").textContent="00:00";$("duration").textContent="00:00";$("seek").value=0;$("main-mask").replaceChildren();$("compare-mask").replaceChildren();try{localStorage.setItem("lumi-video",item.id);}catch{}renderLibrary();showPage("player");updateControls();await refreshJobs(state.modelId);}
async function sendVideo(file){if(!file||state.uploading)return;if(!/\.(mp4|webm|mov|m4v)$/i.test(file.name))return toast("MP4, WEBM 또는 MOV 영상을 선택해 주세요.",true);if(file.size>(state.config.video_limit_mb||300)*1048576)return toast("영상은 "+(state.config.video_limit_mb||300)+" MB 이하로 올려 주세요.",true);state.uploading=true;$("upload-percent").textContent="0%";$("upload-bar").style.width="0%";showPage("player");$("upload-progress").hidden=false;$("upload-label").textContent="영상 업로드 중";$("upload-button").disabled=true;updateControls();try{const item=await upload("/api/videos",file,{},p=>{$("upload-percent").textContent=p+"%";$("upload-bar").style.width=p+"%";if(p===100)$("upload-label").textContent="영상 준비 중";});state.videos=await api("/api/videos");await selectVideo(item);toast("영상이 추가되었습니다.");}catch(e){toast(e.message,true);}finally{state.uploading=false;$("upload-progress").hidden=true;$("upload-button").disabled=false;$("video-file").value="";updateControls();}}
function formatElapsed(seconds) {
  const total = Math.max(0, Math.floor(seconds));
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor(total / 60) % 60;
  const parts = [];
  if (hours) parts.push(hours + "시간");
  if (minutes) parts.push(minutes + "분");
  parts.push(total % 60 + "초");
  return parts.join(" ");
}

function jobTimeText(job, now) {
  const queued = job.status === "queued";
  const running = job.status === "running";
  const from = Date.parse(queued ? job.created_at : job.started_at || job.created_at);
  const to = queued || running ? now : Date.parse(job.updated_at || job.created_at);
  if (!Number.isFinite(from) || !Number.isFinite(to)) return "";

  const label = queued ? "대기" : running ? "경과" : "소요";
  const elapsed = label + " " + formatElapsed((to - from) / 1000);
  if (!running) return elapsed;

  const remaining = Math.ceil((Date.parse(job.estimated_finish_at) - now) / 1000);
  return elapsed + " · " + (remaining > 0 ? "약 " + formatElapsed(remaining) + " 남음" : "예상 계산 중");
}

function jobProgress(job, title, now) {
  const working = job.status === "queued" || job.status === "running";
  const percent = job.status === "completed" ? 100 :
    Number.isInteger(job.progress) ? Math.max(0, Math.min(99, job.progress)) :
    job.status === "queued" ? 0 : null;
  const timing = jobTimeText(job, now);
  if (!working && percent === null && !timing) return null;

  const gauge = el("div", "job-progress");
  if (working || percent !== null) {
    const bar = el("progress");
    bar.max = 100;
    bar.setAttribute("aria-label", title + " 진행률");
    gauge.append(bar);
    if (percent !== null) {
      bar.value = percent;
      gauge.append(el("span", "job-progress-value", percent + "%"));
    }
  }
  if (timing) gauge.append(el("span", "job-progress-time", timing));
  return gauge;
}

function removableHistory(job) {
  return !job.history_hidden && ["completed", "failed", "cancelled"].includes(job.status);
}

async function clearHistory(jobs, confirmAll = false) {
  const item = state.current;
  if (!item || !jobs.length) return;
  if (confirmAll && !window.confirm(item.name + "의 종료된 처리 내역 " + jobs.length + "건을 모두 삭제할까요?")) return;
  try {
    await api("/api/videos/" + encodeURIComponent(item.id) + "/history/clear", {
      method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(jobs.map(job => job.id))
    });
    if (state.current?.id === item.id) await refreshJobs();
  } catch (error) { toast(error.message, true); }
}

$("clear-job-history").onclick = () => clearHistory(currentJobs().filter(removableHistory), true);

function renderJobs() {
  const list = $("jobs-list"), jobs = currentJobs().filter(job => !job.history_hidden);
  const scroll = list.scrollTop;
  const renderedAt = Date.now();
  const focused = list.contains(document.activeElement) ? document.activeElement.dataset.jobAction : null;
  let restoreFocus = null;
  list.replaceChildren();
  $("job-count").textContent = jobs.length;
  $("clear-job-history").disabled = !jobs.some(removableHistory);
  if (!jobs.length) {
    const empty = el("div", "jobs-empty");
    empty.innerHTML = icon("clock");
    empty.append(el("span", "", "처리 내역이 없습니다"));
    list.append(empty);
    return;
  }

  for (const job of jobs) {
    const row = el("div", "job-item");
    const working = job.status === "queued" || job.status === "running";
    const completed = job.status === "completed";
    const failed = job.status === "failed";
    const kind = completed ? "complete" : failed ? "failed" : "";
    const symbol = el("span", job.status === "running" ? "spinner" : "job-icon " + kind);
    if (job.status !== "running") symbol.innerHTML = icon(completed ? "check" : job.status === "queued" ? "clock" : "close");
    const model = state.models.find(item => item.id === job.model_id);
    const mode = ["b2", "reference"].includes(model?.format) ? (jobAnalysisMode(job) === "detect" ? " · 원본 검사" : " · 보정 검증") : "";
    const title = job.kind === "subtitles" ? "자막" : (model?.name || "영상 분석") + mode;
    const info = el("div", "job-info");
    info.append(el("strong", "", title), el("small", "", failed && job.error ? job.error : job.stage));
    const gauge = jobProgress(job, title, renderedAt);
    if (gauge) info.append(gauge);
    row.append(symbol, info);

    let action;
    if (working) {
      action = el("button", "", "취소");
      action.onclick = async () => {
        try {
          await api("/api/jobs/" + job.id + "/cancel", {method: "POST"});
          await refreshJobs();
        } catch (error) { toast(error.message, true); }
      };
    } else if (failed) {
      row.title = job.error;
      action = el("button", "", "확인");
      action.onclick = () => toast(job.error, true);
    } else if (completed && job.kind === "analysis" && isSelectableModel(model)) {
      action = el("button", "", "보기");
      action.onclick = () => {
        state.modelId = job.model_id;
        if (supportsAnalysisModes()) setAnalysisMode(jobAnalysisMode(job));
        state.hazardSelection.set(state.modelId, new Set(job.hazard_types || supportedHazardTypes()));
        renderModels();
        switchView(canShowResult(chosenResult()) ? "result" : "original");
      };
    }
    if (action) {
      action.type = "button";
      action.dataset.jobAction = job.id + ":" + action.textContent;
      if (action.dataset.jobAction === focused) restoreFocus = action;
      row.append(action);
    }
    if (removableHistory(job)) {
      const remove = el("button", "job-delete");
      remove.type = "button";
      remove.title = title + " 처리 내역 삭제";
      remove.setAttribute("aria-label", remove.title);
      remove.innerHTML = icon("trash");
      remove.dataset.jobAction = job.id + ":delete";
      if (remove.dataset.jobAction === focused) restoreFocus = remove;
      remove.onclick = () => clearHistory([job]);
      row.append(remove);
    }
    list.append(row);
  }

  list.scrollTop = scroll;
  restoreFocus?.focus({preventScroll: true});
}

async function refreshJobs(openingModel = null){if(!state.current)return;const id=state.current.id,version=state.version;try{const jobs=await api("/api/jobs?video_id="+encodeURIComponent(id));if(version!==state.version)return;state.jobs=jobs;
  if (openingModel === state.modelId && !chosenJob()) {
    const saved = jobs.find(job => job.kind === "analysis" && job.status === "completed" &&
      state.models.some(model => isSelectableModel(model) && model.id === job.model_id &&
        (supportsAnalysisModes(model) ? state.analysisMode : "verify") === jobAnalysisMode(job) &&
        matchesHazardScope(job, model)));
    if (saved) {
      state.modelId = saved.model_id;
      renderModels();
    }
  }
  renderJobs();updateControls();if(state.view!=="original")switchView(canShowResult(chosenResult())?state.view:"original");if(jobs.some(j=>["queued","running"].includes(j.status))&&!state.polling){state.polling=true;setTimeout(async()=>{state.polling=false;await refreshJobs();},1500);}}catch(e){toast(e.message,true);}}
async function startAnalysis() {
  if (!state.current || $("analyze").disabled) return;
  const body = {video_id: state.current.id, model_id: state.modelId, kind: "analysis", analysis_mode: analysisMode()};
  const selected = selectedHazardTypes();
  if (selected.length && selected.length < supportedHazardTypes().length) body.hazard_types = selected;
  try {
    await api("/api/jobs", {
      method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body),
    });
    toast("분석을 시작합니다.");
    await refreshJobs();
  } catch (error) {
    toast(error.message, true);
  }
}
const playbackLayout = new ResizeObserver(() => {
  stageShell.style.setProperty("--controls-height", transport.getBoundingClientRect().height + "px");
});
playbackLayout.observe(transport);

function switchView(mode){const result=chosenResult();if(mode!=="original"&&!canShowResult(result))return;const wasPlaying=!video.paused,t=video.currentTime||0;state.view=mode;$("stage").classList.toggle("compare-mode",mode==="compare");$("compare-pane").hidden=mode!=="compare";$("main-label").textContent=mode==="result"?"보정본":"원본";const mainSource=mode==="result"&&result?.kind==="video"?resultVideoUrl(result):state.current?.url;if(mainSource&&video.src!==new URL(mainSource,location.href).href){video.src=mainSource;const requested=video.src;video.addEventListener("loadedmetadata",()=>{if(video.src!==requested)return;video.currentTime=Math.min(t,video.duration||t);if(wasPlaying)video.play().catch(()=>{});},{once:true});}if(mode==="compare"){const source=result.kind==="video"?resultVideoUrl(result):state.current.url;if(compare.src!==new URL(source,location.href).href)compare.src=source;const sync=()=>{compare.currentTime=video.currentTime;compare.playbackRate=video.playbackRate;if(!video.paused)compare.play().catch(()=>{});};if(compare.readyState>=1)sync();else compare.addEventListener("loadedmetadata",sync,{once:true});}else compare.pause();updateControls();paintRegions();}
function positionLayer(v,layer){if(!v.videoWidth||!v.videoHeight)return;const ratio=Math.min(v.clientWidth/v.videoWidth,v.clientHeight/v.videoHeight);const w=v.videoWidth*ratio,h=v.videoHeight*ratio;Object.assign(layer.style,{width:w+"px",height:h+"px",left:(v.clientWidth-w)/2+"px",top:(v.clientHeight-h)/2+"px"});}
let lastMask="";
function paintRegions(force=false,time=video.currentTime){const result=chosenResult();const regions=state.view!=="original"&&result?.kind==="regions"?(result.regions||[]).filter(r=>time>=r.start&&time<r.end):[];const key=JSON.stringify([state.view,regions]);const main=$("main-mask"),second=$("compare-mask");positionLayer(video,main);positionLayer(compare,second);if(!force&&key===lastMask)return;lastMask=key;main.replaceChildren();second.replaceChildren();const target=state.view==="compare"?second:main;for(const r of regions){const node=el("div","mask-region");Object.assign(node.style,{left:r.x*100+"%",top:r.y*100+"%",width:r.width*100+"%",height:r.height*100+"%",opacity:r.opacity});target.append(node);}}
function tick(mediaTime=video.currentTime){const duration=Number.isFinite(video.duration)?video.duration:0;$("current-time").textContent=formatTime(mediaTime);$("duration").textContent=formatTime(duration);$("seek").value=duration?mediaTime/duration*1000:0;const percentage=duration?mediaTime/duration*100:0;$("seek").style.background="linear-gradient(to right,var(--orange) "+percentage+"%,var(--track) "+percentage+"%)";if(state.view==="compare"&&compare.readyState>=2&&Math.abs(compare.currentTime-mediaTime)>.15)compare.currentTime=mediaTime;paintRegions(false,mediaTime);}
function frame(){video.requestVideoFrameCallback((_,meta)=>{tick(meta.mediaTime);frame();});}
async function togglePlay() {
  if (!state.current) return;
  if (!video.paused) {
    video.pause();
    return;
  }
  try {
    if (video.ended) video.currentTime = 0;
    await video.play();
  } catch {
    toast("이 브라우저에서 재생할 수 없는 영상입니다. H.264 MP4를 사용해 주세요.", true);
  }
}
function playing(){const paused=video.paused;stageShell.classList.toggle("is-playing",!paused);$("play").innerHTML=icon(paused?"play":"pause");$("play").setAttribute("aria-label",paused?"재생":"일시 정지");$("center-play").hidden=!paused;if(state.view==="compare"){if(paused)compare.pause();else{compare.currentTime=video.currentTime;compare.playbackRate=video.playbackRate;compare.play().catch(()=>{});}}}
function updateVolumeControls(){const muted=video.muted||video.volume===0;$("mute").innerHTML=icon(muted?"mute":"volume");$("mute").setAttribute("aria-label",muted?"음소거 해제":"음소거");$("volume").value=video.muted?0:video.volume;}
function mute(){if(video.muted||video.volume===0){video.muted=false;if(video.volume===0)video.volume=.8;}else video.muted=true;updateVolumeControls();}
video.addEventListener("volumechange",updateVolumeControls);
function modelPicked(file){$("save-model").disabled=!file;if(!file)return;$("model-file-name").textContent=file.name;if(!$("model-name").value)$("model-name").value=file.name.replace(/\.[^.]+$/,"");}
async function saveModel(event){event.preventDefault();const file=$("model-file").files[0];if(!file)return toast("모델 파일을 선택해 주세요.",true);if(file.size>(state.config.model_limit_mb||1024)*1048576)return toast("모델 파일 크기를 확인해 주세요.",true);$("save-model").disabled=true;$("model-upload-status").textContent="업로드 중";try{const model=await upload("/api/models",file,{name:$("model-name").value,input_range:$("input-range").value},p=>$("model-upload-status").textContent=p+"%");state.models=await api("/api/models");state.modelId=model.id;renderModels();if(state.current)switchView("original");$("model-form").reset();$("model-file-name").textContent="모델 파일 선택";$("model-dialog").close();toast("모델이 추가되었습니다.");}catch(e){toast(e.message,true);}finally{$("save-model").disabled=!$("model-file").files.length;$("model-upload-status").textContent="";}}
$("upload-button").onclick=()=>$("video-file").click();$("dropzone").onclick=()=>$("video-file").click();$("dropzone").onkeydown=e=>{if(["Enter"," "].includes(e.key)){e.preventDefault();$("video-file").click();}};$("video-file").onchange=e=>sendVideo(e.target.files[0]);
let stageDragDepth = 0;
const isFileDrag = event => Array.from(event.dataTransfer?.types || []).includes("Files");
function clearStageDrag(){stageDragDepth=0;$("stage").classList.remove("dragover");}
$("stage").addEventListener("dragenter",event=>{if(!isFileDrag(event))return;event.preventDefault();stageDragDepth++;$("stage").classList.add("dragover");});
$("stage").addEventListener("dragover",event=>{if(isFileDrag(event))event.preventDefault();});
$("stage").addEventListener("dragleave",()=>{if(--stageDragDepth<=0)clearStageDrag();});
$("stage").addEventListener("drop",event=>{event.preventDefault();clearStageDrag();sendVideo(event.dataTransfer.files[0]);});
window.addEventListener("dragover",event=>{if(isFileDrag(event))event.preventDefault();});
window.addEventListener("drop",event=>{if(isFileDrag(event))event.preventDefault();clearStageDrag();});
window.addEventListener("dragend",clearStageDrag);
$("nav-player").onclick=()=>showPage("player");$("nav-library").onclick=() =>showPage("library");$("show-library").onclick=()=>showPage("library");$("nav-models").onclick=$("add-model").onclick=()=>$("model-dialog").showModal();$("close-model-dialog").onclick=()=>$("model-dialog").close();$("model-dialog").addEventListener("click",e=>{if(e.target===$("model-dialog")){const r=$("model-dialog").getBoundingClientRect();if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)$("model-dialog").close();}});$("model-form").onsubmit=saveModel;$("model-file").onchange=e=>modelPicked(e.target.files[0]);for(const name of["dragenter","dragover"])$("model-drop").addEventListener(name,e=>{e.preventDefault();$("model-drop").classList.add("dragover");});$("model-drop").addEventListener("dragleave",()=>$("model-drop").classList.remove("dragover"));$("model-drop").addEventListener("drop",e=>{e.preventDefault();$("model-drop").classList.remove("dragover");const file=e.dataTransfer.files[0];if(file){const transfer=new DataTransfer();transfer.items.add(file);$("model-file").files=transfer.files;modelPicked(file);}});
$("analysis-mode").addEventListener("change", event => {
  if (event.target.name !== "analysis-mode") return;
  setAnalysisMode(event.target.value);
  switchView("original");
});
$("model-select").onchange=e=>{state.modelId=e.target.value;switchView("original");renderModels();};$("analyze").onclick=()=>{$("model-analysis-menu").hidePopover();startAnalysis();};$("play").onclick=$("center-play").onclick=togglePlay;video.onclick=togglePlay;video.volume=.8;video.addEventListener("play",playing);video.addEventListener("pause",playing);video.addEventListener("ended",playing);video.addEventListener("timeupdate",()=>tick());video.addEventListener("seeking",()=>{if(state.view==="compare"&&compare.readyState>=1)compare.currentTime=video.currentTime;});video.addEventListener("ratechange",()=>compare.playbackRate=video.playbackRate);video.addEventListener("loadedmetadata",()=>{$("center-play").hidden=!video.paused;$("resolution").textContent=video.videoWidth+" × "+video.videoHeight;for(const id of["play","mute","volume","seek","speed","fullscreen"])$(id).disabled=false;tick();paintRegions(true);});video.addEventListener("error",()=>{if(video.getAttribute("src")){$("resolution").textContent="재생 불가";$("play").disabled=true;$("center-play").hidden=true;toast("이 브라우저에서 영상 코덱을 재생할 수 없습니다.",true);}});$("seek").oninput=e=>{if(Number.isFinite(video.duration))video.currentTime=Number(e.target.value)/1000*video.duration;};$("mute").onclick=mute;$("volume").oninput=e=>{video.volume=Number(e.target.value);video.muted=video.volume===0;$("mute").innerHTML=icon(video.muted?"mute":"volume");};$("speed").onchange=e=>video.playbackRate=Number(e.target.value);$("fullscreen").onclick=async()=>{try{if(document.fullscreenElement)await document.exitFullscreen();else await $("stage-shell").requestFullscreen();}catch{toast("전체 화면을 사용할 수 없습니다.",true);}};document.querySelectorAll("[data-view]").forEach(b=>b.onclick=()=>switchView(b.dataset.view));document.querySelectorAll("[data-size]").forEach(b=>b.onclick=()=>{document.body.classList.remove("subtitle-small","subtitle-large");if(b.dataset.size!=="medium")document.body.classList.add("subtitle-"+b.dataset.size);document.querySelectorAll("[data-size]").forEach(x=>{x.classList.toggle("selected",x===b);x.setAttribute("aria-pressed",String(x===b));});});document.addEventListener("keydown",e=>{if(!state.current||$("model-dialog").open||e.target.closest("input,select,textarea,button,a"))return;if(e.code==="Space"){e.preventDefault();togglePlay();}else if(e.key==="ArrowRight"){e.preventDefault();video.currentTime=Math.min(video.duration,video.currentTime+5);}else if(e.key==="ArrowLeft"){e.preventDefault();video.currentTime=Math.max(0,video.currentTime-5);}else if(e.key.toLowerCase()==="m")mute();else if(e.key.toLowerCase()==="f")$("fullscreen").click();});new ResizeObserver(()=>paintRegions(true)).observe($("stage"));if("requestVideoFrameCallback"in video)frame();
async function boot(){try{[state.config,state.videos,state.models]=await Promise.all([api("/api/config"),api("/api/videos"),api("/api/models")]);$("connection-title").textContent=state.config.inference_configured?"모델 연결됨":"모델 연결 안 됨";$("connection-title").parentElement.dataset.state=state.config.inference_configured?"ready":"waiting";$("connection-detail").textContent=window.LUMI_LOCAL?"로컬 미리보기":"웹플레이어";renderModels();renderLibrary();let saved;try{saved=localStorage.getItem("lumi-video");if(localStorage.getItem("lumi-analysis-mode")==="detect")state.analysisMode="detect";}catch{}updateControls();const current=state.videos.find(v=>v.id===saved);if(current)await selectVideo(current);}catch(e){updateChatControls();$("connection-title").textContent="서버 연결 끊김";$("connection-title").parentElement.dataset.state="error";$("connection-detail").textContent="잠시 후 다시 접속해 주세요";toast(e.message,true);}}
boot();

$("model-drop").addEventListener("keydown",e=>{if(["Enter"," "].includes(e.key)){e.preventDefault();$("model-file").click();}});

$("connection-status").onclick=()=>$("model-dialog").showModal();
$("brand-home").onclick=e=>{e.preventDefault();showPage("player");};
$("wide-view").onclick=()=>{
 const wide=document.body.classList.toggle("wide-view");
 $("wide-view").querySelector("use").setAttribute("href", wide ? "#i-compact" : "#i-wide");
 $("wide-view").setAttribute("aria-pressed",String(wide));
 $("wide-view").setAttribute("aria-label",wide?"기본 보기":"넓게 보기");
 $("wide-view").title=wide?"기본 보기":"넓게 보기";
 $("wide-view-label").textContent=wide?"기본 보기":"넓게 보기";
};
for(const id of["play","mute","fullscreen"]){
 const button=$(id);button.title=button.getAttribute("aria-label");
 new MutationObserver(()=>button.title=button.getAttribute("aria-label")).observe(button,{attributes:true,attributeFilter:["aria-label"]});
}
