import { bindYouTube } from "./player/youtube.js";
import { bindAnalysisControls, renderModels, updateControls } from "./analysis/controls.js";
import { renderJobs, startAnalysis } from "./analysis/jobs.js";
import { rememberModel, setAnalysisMode } from "./analysis/model.js";
import { updateChatControls } from "./chat/conversation.js";
import { api } from "./common/http.js";
import { state } from "./common/state.js";
import { $, toast } from "./common/ui.js";
import { renderLibrary, selectVideo, sendVideo, showPage } from "./library/videos.js";
import { switchView } from "./player/playback.js";

bindAnalysisControls(switchView);
$("model-select").onchange = (e) => {
  rememberModel(e.target.value);
  switchView("original");
  renderModels();
  renderJobs();
};
$("menu-analyze").onclick = startAnalysis;
async function boot() {
  try {
    [state.config, state.videos, state.models] = await Promise.all([
      api("/api/config"),
      api("/api/videos"),
      api("/api/models"),
    ]);
    $("connection-title").textContent = state.config.inference_configured ? "모델 연결됨" : "모델 연결 안 됨";
    $("connection-title").parentElement.dataset.state = state.config.inference_configured
      ? "ready"
      : "waiting";
    $("connection-detail").textContent = "웹플레이어";
    const notice = $("ai-notice");
    notice.textContent = state.config.explanation_notice || "";
    notice.hidden = !state.config.explanation_notice;
    renderModels();
    renderLibrary();
    let saved;
    try {
      saved = localStorage.getItem("lumi-video");
      if (localStorage.getItem("lumi-analysis-mode") === "detect") state.analysisMode = "detect";
    } catch {}
    updateControls();
    const current = state.videos.find((v) => v.id === saved);
    if (current) await selectVideo(current);
  } catch (e) {
    updateChatControls();
    $("connection-title").textContent = "서버 연결 끊김";
    $("connection-title").parentElement.dataset.state = "error";
    $("connection-detail").textContent = "잠시 후 다시 접속해 주세요";
    toast(e.message, true);
  }
}
async function importForR2({ file, video }) {
  if (video) {
    state.videos = [video, ...state.videos.filter(item => item.id !== video.id)];
    await selectVideo(video);
  }
  const item = video || await sendVideo(file);
  if (!item || state.current?.id !== item.id) return;
  rememberModel("lumi-stft-1-1");
  setAnalysisMode("verify");
  state.hazardSelection.delete(state.modelId);
  renderModels();
  renderJobs();
  if ($("menu-analyze").disabled) {
    toast("영상을 저장했습니다. R2 처리 내역과 연결 상태를 확인해 주세요.", true);
    return;
  }
  await startAnalysis();
}

bindYouTube(showPage, importForR2);
boot().finally(() => { $("youtube-share").disabled = $("youtube-button").disabled = false; });

$("brand-home").onclick = (e) => {
  e.preventDefault();
  showPage("player");
};
