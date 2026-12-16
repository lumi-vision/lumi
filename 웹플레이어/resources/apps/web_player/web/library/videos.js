import { stopLive } from "../player/live.js";
import { updateControls } from "../analysis/controls.js";
import { refreshJobs, renderJobs } from "../analysis/jobs.js";
import { forgetConversation } from "../chat/conversation.js";
import { api, upload } from "../common/http.js";
import { state } from "../common/state.js";
import { $, bytes, compare, el, icon, stageShell, toast, video } from "../common/ui.js";
import { dangerSkip, riskTimeline } from "../player/timeline.js";

function libraryTile(item) {
  const current = state.current?.id === item.id;
  const button = el("button", "video-tile" + (current ? " current" : ""));
  button.type = "button";
  button.setAttribute("aria-label", item.name + (current ? " · 현재 영상" : " 재생"));
  if (current) button.setAttribute("aria-current", "true");
  const cover = el("div", "tile-cover");
  const thumb = el("video");
  thumb.src = item.url + "#t=0.2";
  thumb.muted = true;
  thumb.preload = "metadata";
  thumb.playsInline = true;
  cover.append(thumb);
  if (current) cover.append(el("span", "tile-badge", "현재 영상"));
  const info = el("div", "tile-info");
  info.append(
    el("strong", "tile-title", item.name),
    el("small", "", bytes(item.size) + " · " + new Date(item.created_at).toLocaleDateString("ko-KR")),
  );
  button.append(cover, info);
  button.onclick = () => selectVideo(item);
  const entry = el("div", "video-entry");
  const remove = el("button", "icon-button video-delete");
  remove.innerHTML = icon("trash");
  remove.title = "영상 삭제";
  remove.type = "button";
  remove.setAttribute("aria-label", item.name + " 삭제");
  remove.disabled = state.deletingVideos.has(item.id);
  remove.onclick = () => deleteVideos([item]);
  entry.append(button, remove);
  return entry;
}
function clearSelectedVideo() {
  state.version++;
  state.current = null;
  state.jobs = [];
  state.selectedJobId = null;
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

  $("current-time").textContent = "00:00";
  $("duration").textContent = "00:00";
  $("seek").value = 0;
  $("seek").style.removeProperty("background");
  $("main-mask").replaceChildren();
  $("compare-mask").replaceChildren();
  for (const id of ["play", "mute", "volume", "seek", "speed", "fullscreen"]) $(id).disabled = true;
  try {
    localStorage.removeItem("lumi-video");
  } catch {}
  renderJobs();
  updateControls();
}

$("delete-library").onclick = () => deleteVideos([...state.videos], true);

async function deleteVideos(items, bulk = false) {
  if (!items.length || items.some((item) => state.deletingVideos.has(item.id))) return;
  const ids = new Set(items.map((item) => item.id));
  const target = bulk ? "보관함의 영상 " + ids.size + "개를 모두" : "“" + items[0].name + "” 영상을";
  if (
    !window.confirm(
      target + " 삭제할까요? 연결된 보정본, 자막, 처리 내역도 함께 삭제되며 복구할 수 없습니다.",
    )
  )
    return;
  for (const id of ids) state.deletingVideos.add(id);
  if (ids.has(state.current?.id)) {
    video.pause();
    compare.pause();
  }
  renderLibrary();
  try {
    if (bulk) {
      await api("/api/videos/bulk-delete", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify([...ids]),
      });
    } else {
      await api("/api/videos/" + encodeURIComponent(items[0].id), { method: "DELETE" });
    }
    state.videos = state.videos.filter((item) => !ids.has(item.id));
    for (const id of ids) forgetConversation(id);
    if (ids.has(state.current?.id)) clearSelectedVideo();
    toast(bulk ? "선택한 영상이 모두 삭제되었습니다." : "영상이 삭제되었습니다.");
  } catch (error) {
    toast(error.message, true);
  } finally {
    for (const id of ids) state.deletingVideos.delete(id);
    renderLibrary();
  }
}

function renderLibrary() {
  $("delete-library").disabled = !state.videos.length || state.deletingVideos.size > 0;
  const recent = $("video-library"),
    all = $("full-library-grid");
  recent.replaceChildren();
  all.replaceChildren();
  if (!state.videos.length) {
    for (const target of [recent, all]) {
      const empty = el("div", "library-empty");
      empty.innerHTML = icon("folder");
      empty.append(el("span", "", "추가한 영상이 여기에 표시됩니다"));
      target.append(empty);
    }
  } else {
    state.videos.slice(0, 3).forEach((v) => recent.append(libraryTile(v)));
    state.videos.forEach((v) => all.append(libraryTile(v)));
  }
  $("video-count").textContent = state.videos.length;
  $("library-count").textContent = state.videos.length;
  $("full-library-count").textContent = state.videos.length + "개";
}
function showPage(page) {
  const youtube = page === "youtube";
  if (youtube) {
    video.pause();
    compare.pause();
  } else {
    stopLive();
    $("youtube-frame").replaceChildren();
    $("youtube-external").removeAttribute("href");
  }
  $("youtube-view").hidden = !youtube;
  for (const name of ["player", "library"]) {
    const link = $("nav-" + name);
    if (name === (youtube ? "player" : page)) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  const library = page === "library";
  $("player-view").hidden = library || youtube;
  $("full-library").hidden = !library;
  $("nav-player").classList.toggle("active", !library);
  $("nav-library").classList.toggle("active", library);
  $("page-title").textContent = library ? "영상 보관함" : youtube ? "YouTube" : "플레이어";
}
async function selectVideo(item) {
  if (state.deletingVideos.has(item.id)) return;
  state.version++;
  dangerSkip.reset();
  riskTimeline.setSegments();
  state.current = item;
  state.jobs = [];
  state.selectedJobId = null;
  state.view = "original";
  video.pause();
  compare.pause();
  for (const id of ["play", "mute", "volume", "seek", "speed", "fullscreen"]) $(id).disabled = true;
  video.src = item.url;
  compare.removeAttribute("src");
  $("dropzone").hidden = true;
  $("main-pane").hidden = false;
  $("compare-pane").hidden = true;
  $("main-label").textContent = "원본";
  $("stage").classList.remove("compare-mode");
  document.body.classList.add("has-video");
  $("active-filename").textContent = item.name;
  $("active-filename").title = item.name;
  $("current-time").textContent = "00:00";
  $("duration").textContent = "00:00";
  $("seek").value = 0;
  $("main-mask").replaceChildren();
  $("compare-mask").replaceChildren();
  try {
    localStorage.setItem("lumi-video", item.id);
  } catch {}
  renderLibrary();
  showPage("player");
  updateControls();
  await refreshJobs(state.modelId);
}
async function sendVideo(file) {
  if (!file || state.uploading) return;
  if (!/\.(mp4|webm|mov|m4v)$/i.test(file.name))
    return toast("MP4, WEBM 또는 MOV 영상을 선택해 주세요.", true);
  if (file.size > (state.config.video_limit_mb || 300) * 1048576)
    return toast("영상은 " + (state.config.video_limit_mb || 300) + " MB 이하로 올려 주세요.", true);
  state.uploading = true;
  $("upload-percent").textContent = "0%";
  $("upload-bar").style.width = "0%";
  showPage("player");
  $("upload-progress").hidden = false;
  $("upload-label").textContent = "영상 업로드 중";
  $("upload-button").disabled = $("youtube-share").disabled = $("youtube-button").disabled = true;
  updateControls();
  try {
    const item = await upload("/api/videos", file, {}, (p) => {
      $("upload-percent").textContent = p + "%";
      $("upload-bar").style.width = p + "%";
      if (p === 100) $("upload-label").textContent = "영상 준비 중";
    });
    state.videos = await api("/api/videos");
    await selectVideo(item);
    toast("영상이 추가되었습니다.");
    return item;
  } catch (e) {
    toast(e.message, true);
  } finally {
    state.uploading = false;
    $("upload-progress").hidden = true;
    $("upload-button").disabled = $("youtube-share").disabled = $("youtube-button").disabled = false;
    $("video-file").value = "";
    updateControls();
  }
}
$("upload-button").onclick = () => $("video-file").click();
$("dropzone").onclick = () => $("video-file").click();
$("dropzone").onkeydown = (e) => {
  if (["Enter", " "].includes(e.key)) {
    e.preventDefault();
    $("video-file").click();
  }
};
$("video-file").onchange = (e) => sendVideo(e.target.files[0]);
let stageDragDepth = 0;
const isFileDrag = (event) => Array.from(event.dataTransfer?.types || []).includes("Files");
function clearStageDrag() {
  stageDragDepth = 0;
  $("stage").classList.remove("dragover");
}
$("stage").addEventListener("dragenter", (event) => {
  if (!isFileDrag(event)) return;
  event.preventDefault();
  stageDragDepth++;
  $("stage").classList.add("dragover");
});
$("stage").addEventListener("dragover", (event) => {
  if (isFileDrag(event)) event.preventDefault();
});
$("stage").addEventListener("dragleave", () => {
  if (--stageDragDepth <= 0) clearStageDrag();
});
$("stage").addEventListener("drop", (event) => {
  event.preventDefault();
  clearStageDrag();
  sendVideo(event.dataTransfer.files[0]);
});
window.addEventListener("dragover", (event) => {
  if (isFileDrag(event)) event.preventDefault();
});
window.addEventListener("drop", (event) => {
  if (isFileDrag(event)) event.preventDefault();
  clearStageDrag();
});
window.addEventListener("dragend", clearStageDrag);
$("nav-player").onclick = () => showPage("player");
$("nav-library").onclick = () => showPage("library");
$("show-library").onclick = () => showPage("library");

export { renderLibrary, selectVideo, sendVideo, showPage };
