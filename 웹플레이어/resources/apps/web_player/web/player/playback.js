import { updateControls } from "../analysis/controls.js";
import { canShowResult, chosenResult, resultVideoUrl } from "../analysis/model.js";
import { state } from "../common/state.js";
import { $, compare, el, formatTime, icon, stageShell, toast, transport, video } from "../common/ui.js";

const menuToggles = transport.querySelectorAll("button[popovertarget]");
function positionPlaybackMenu() {
  for (const toggle of menuToggles) {
    const menu = toggle.popoverTargetElement;
    if (!menu.matches(":popover-open")) continue;
    const anchor = toggle.getBoundingClientRect();
    const { width, height } = menu.getBoundingClientRect();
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
window.addEventListener("scroll", positionPlaybackMenu, { passive: true });

const playbackLayout = new ResizeObserver(() => {
  stageShell.style.setProperty("--controls-height", transport.getBoundingClientRect().height + "px");
});
playbackLayout.observe(transport);

function switchView(mode) {
  const result = chosenResult();
  if (mode !== "original" && !canShowResult(result)) return;
  const wasPlaying = !video.paused,
    t = video.currentTime || 0;
  state.view = mode;
  $("stage").classList.toggle("compare-mode", mode === "compare");
  $("compare-pane").hidden = mode !== "compare";
  $("main-label").textContent = mode === "result" ? "보정본" : "원본";
  const mainSource =
    mode === "result" && result?.kind === "video" ? resultVideoUrl(result) : state.current?.url;
  if (mainSource && video.src !== new URL(mainSource, location.href).href) {
    video.src = mainSource;
    const requested = video.src;
    video.addEventListener(
      "loadedmetadata",
      () => {
        if (video.src !== requested) return;
        video.currentTime = Math.min(t, video.duration || t);
        if (wasPlaying) video.play().catch(() => {});
      },
      { once: true },
    );
  }
  if (mode === "compare") {
    const source = result.kind === "video" ? resultVideoUrl(result) : state.current.url;
    if (compare.src !== new URL(source, location.href).href) compare.src = source;
    const sync = () => {
      compare.currentTime = video.currentTime;
      compare.playbackRate = video.playbackRate;
      if (!video.paused) compare.play().catch(() => {});
    };
    if (compare.readyState >= 1) sync();
    else compare.addEventListener("loadedmetadata", sync, { once: true });
  } else compare.pause();
  updateControls();
  paintRegions();
}
function positionLayer(v, layer) {
  if (!v.videoWidth || !v.videoHeight) return;
  const ratio = Math.min(v.clientWidth / v.videoWidth, v.clientHeight / v.videoHeight);
  const w = v.videoWidth * ratio,
    h = v.videoHeight * ratio;
  Object.assign(layer.style, {
    width: w + "px",
    height: h + "px",
    left: (v.clientWidth - w) / 2 + "px",
    top: (v.clientHeight - h) / 2 + "px",
  });
}
let lastMask = "";
function paintRegions(force = false, time = video.currentTime) {
  const result = chosenResult();
  const regions =
    state.view !== "original" && result?.kind === "regions"
      ? (result.regions || []).filter((r) => time >= r.start && time < r.end)
      : [];
  const key = JSON.stringify([state.view, regions]);
  const main = $("main-mask"),
    second = $("compare-mask");
  positionLayer(video, main);
  positionLayer(compare, second);
  if (!force && key === lastMask) return;
  lastMask = key;
  main.replaceChildren();
  second.replaceChildren();
  const target = state.view === "compare" ? second : main;
  for (const r of regions) {
    const node = el("div", "mask-region");
    Object.assign(node.style, {
      left: r.x * 100 + "%",
      top: r.y * 100 + "%",
      width: r.width * 100 + "%",
      height: r.height * 100 + "%",
      opacity: r.opacity,
    });
    target.append(node);
  }
}
function tick(mediaTime = video.currentTime) {
  const duration = Number.isFinite(video.duration) ? video.duration : 0;
  $("current-time").textContent = formatTime(mediaTime);
  $("duration").textContent = formatTime(duration);
  $("seek").value = duration ? (mediaTime / duration) * 1000 : 0;
  const percentage = duration ? (mediaTime / duration) * 100 : 0;
  $("seek").style.background =
    "linear-gradient(to right,var(--orange) " + percentage + "%,var(--track) " + percentage + "%)";
  if (state.view === "compare" && compare.readyState >= 2 && Math.abs(compare.currentTime - mediaTime) > 0.15)
    compare.currentTime = mediaTime;
  paintRegions(false, mediaTime);
}
function frame() {
  video.requestVideoFrameCallback((_, meta) => {
    tick(meta.mediaTime);
    frame();
  });
}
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
function playing() {
  const paused = video.paused;
  stageShell.classList.toggle("is-playing", !paused);
  $("play").innerHTML = icon(paused ? "play" : "pause");
  $("play").setAttribute("aria-label", paused ? "재생" : "일시 정지");
  $("center-play").hidden = !paused;
  if (state.view === "compare") {
    if (paused) compare.pause();
    else {
      compare.currentTime = video.currentTime;
      compare.playbackRate = video.playbackRate;
      compare.play().catch(() => {});
    }
  }
}
function updateVolumeControls() {
  const muted = video.muted || video.volume === 0;
  $("mute").innerHTML = icon(muted ? "mute" : "volume");
  $("mute").setAttribute("aria-label", muted ? "음소거 해제" : "음소거");
  $("volume").value = video.muted ? 0 : video.volume;
}
function mute() {
  if (video.muted || video.volume === 0) {
    video.muted = false;
    if (video.volume === 0) video.volume = 0.8;
  } else video.muted = true;
  updateVolumeControls();
}
video.addEventListener("volumechange", updateVolumeControls);
$("wide-view").onclick = () => {
  const wide = document.body.classList.toggle("wide-view");
  $("wide-view")
    .querySelector("use")
    .setAttribute("href", wide ? "#i-compact" : "#i-wide");
  $("wide-view").setAttribute("aria-pressed", String(wide));
  $("wide-view").setAttribute("aria-label", wide ? "기본 보기" : "넓게 보기");
  $("wide-view").title = wide ? "기본 보기" : "넓게 보기";
  $("wide-view-label").textContent = wide ? "기본 보기" : "넓게 보기";
};
for (const id of ["play", "mute", "fullscreen"]) {
  const button = $(id);
  button.title = button.getAttribute("aria-label");
  new MutationObserver(() => (button.title = button.getAttribute("aria-label"))).observe(button, {
    attributes: true,
    attributeFilter: ["aria-label"],
  });
}

$("play").onclick = $("center-play").onclick = togglePlay;
video.onclick = togglePlay;
video.volume = 0.8;
video.addEventListener("play", playing);
video.addEventListener("pause", playing);
video.addEventListener("ended", playing);
video.addEventListener("timeupdate", () => tick());
video.addEventListener("seeking", () => {
  if (state.view === "compare" && compare.readyState >= 1) compare.currentTime = video.currentTime;
});
video.addEventListener("ratechange", () => (compare.playbackRate = video.playbackRate));
video.addEventListener("loadedmetadata", () => {
  $("center-play").hidden = !video.paused;
  for (const id of ["play", "mute", "volume", "seek", "speed", "fullscreen"]) $(id).disabled = false;
  tick();
  paintRegions(true);
});
video.addEventListener("error", () => {
  if (video.getAttribute("src")) {
    $("play").disabled = true;
    $("center-play").hidden = true;
    toast("이 브라우저에서 영상 코덱을 재생할 수 없습니다.", true);
  }
});
$("seek").oninput = (e) => {
  if (Number.isFinite(video.duration)) video.currentTime = (Number(e.target.value) / 1000) * video.duration;
};
$("mute").onclick = mute;
$("volume").oninput = (e) => {
  video.volume = Number(e.target.value);
  video.muted = video.volume === 0;
  $("mute").innerHTML = icon(video.muted ? "mute" : "volume");
};
$("speed").onchange = (e) => (video.playbackRate = Number(e.target.value));
$("fullscreen").onclick = async () => {
  try {
    if (document.fullscreenElement) await document.exitFullscreen();
    else await $("stage-shell").requestFullscreen();
  } catch {
    toast("전체 화면을 사용할 수 없습니다.", true);
  }
};
document.querySelectorAll("[data-view]").forEach((b) => (b.onclick = () => switchView(b.dataset.view)));
document.querySelectorAll("[data-size]").forEach(
  (b) =>
    (b.onclick = () => {
      document.body.classList.remove("subtitle-small", "subtitle-large");
      if (b.dataset.size !== "medium") document.body.classList.add("subtitle-" + b.dataset.size);
      document.querySelectorAll("[data-size]").forEach((x) => {
        x.classList.toggle("selected", x === b);
        x.setAttribute("aria-pressed", String(x === b));
      });
    }),
);
document.addEventListener("keydown", (e) => {
  if ($("player-view").hidden || $("youtube-dialog").open || !state.current || e.target.closest("input,select,textarea,button,a")) return;
  if (e.code === "Space") {
    e.preventDefault();
    togglePlay();
  } else if (e.key === "ArrowRight") {
    e.preventDefault();
    video.currentTime = Math.min(video.duration, video.currentTime + 5);
  } else if (e.key === "ArrowLeft") {
    e.preventDefault();
    video.currentTime = Math.max(0, video.currentTime - 5);
  } else if (e.key.toLowerCase() === "m") mute();
  else if (e.key.toLowerCase() === "f") $("fullscreen").click();
});
new ResizeObserver(() => paintRegions(true)).observe($("stage"));
if ("requestVideoFrameCallback" in video) frame();

export { switchView };
