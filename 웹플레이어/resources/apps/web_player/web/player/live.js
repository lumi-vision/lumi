import { reduceRed } from "./live-color.js";
import { AdaptiveMask } from "./adaptive-mask.js";
import { LivePatternDetector, patternWidth, patternHeight } from "./live-pattern.js";
import { LiveDetector, columns, rows, width, height } from "./live-detector.js";

const byId = (id) => document.getElementById(id);
// WebView2 can capture an application window, while a browser can isolate one tab.
const desktop = Boolean(window.chrome?.webview);
const surfaceType = desktop ? "window" : "browser";
export const shareLabel = desktop ? "창 공유" : "탭 공유";
let session;

function status(text) {
  const message = byId("live-status");
  if (message.textContent !== text) message.textContent = text;
}

function setWindowCapture(active) {
  if (desktop) window.chrome.webview.postMessage(active ? "lumi.capture.start" : "lumi.capture.end");
}

async function toggleLiveFullscreen() {
  const frame = byId("youtube-frame");
  if (!session?.output.isConnected) return;
  try {
    if (document.fullscreenElement === frame) await document.exitFullscreen();
    else await frame.requestFullscreen();
  } catch {
    status("전체 화면을 전환할 수 없습니다.");
  }
}

export function stopLive(message = "") {
  const old = session;
  session = null;
  if (old) {
    setWindowCapture(false);
    if (document.fullscreenElement === byId("youtube-frame")) document.exitFullscreen().catch(() => {});
    clearTimeout(old.watchdog);
    old.listeners?.abort();
    clearInterval(old.healthCheck);
    if (old.callback !== undefined) old.source.cancelVideoFrameCallback(old.callback);
    old.source.srcObject = null;
    old.stream?.getTracks().forEach((track) => track.stop());
    old.output.remove();
    old.output.width = 0;
  }
  byId("live-stop").hidden = true;
  byId("live-full").hidden = true;
  byId("live-start").hidden = false;
  byId("live-status").hidden = !message;
  status(message);
}

function surface(w, h, read = false) {
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const context = canvas.getContext("2d", { willReadFrequently: read });
  if (!context) throw new Error("Canvas unavailable");
  return context;
}

function renderFrames(current, track) {
  const { source, output } = current;
  let detector = new LiveDetector();
  const preview = output.getContext("2d", { alpha: false });
  // Keep the full-resolution snapshot on the accelerated path. Only the
  // much smaller analysis surfaces need CPU readback on every frame.
  const frame = surface(1, 1);
  const sample = surface(width, height, true);
  const spatial = surface(patternWidth, patternHeight, true);
  let pattern;
  let adaptive = new AdaptiveMask();
  const mask = surface(columns, rows);
  const pixels = mask.createImageData(columns, rows);
  let measuredAt = performance.now(), frames = 0, fps = 0;
  function stalled() {
    if (session !== current) return;
    pattern = null;
    adaptive = new AdaptiveMask();
    detector = new LiveDetector();
    lastFlash = { active: false, opacity: detector.opacity };
    preview.clearRect(0, 0, output.width, output.height);
    status("새 화면을 기다리는 중입니다. 영상의 재생 상태를 확인하세요.");
  }
  // A backgrounded viewer may miss its pending callback. Re-arm only that callback
  // on return; a still image must not be counted as another flash or a new frame.
  current.listeners = new AbortController();
  const listener = { signal: current.listeners.signal };
  function requestNext() {
    if (current.callback !== undefined) source.cancelVideoFrameCallback(current.callback);
    current.callback = source.requestVideoFrameCallback(draw);
  }
  function resume() {
    if (session !== current || document.hidden || track.muted || track.readyState !== "live") return;
    requestNext();
    clearTimeout(current.watchdog);
    if (performance.now() - lastVideoFrame > 650) {
      measuredAt = performance.now();
      frames = fps = 0;
    }
    current.watchdog = setTimeout(checkStill, 100);
  }
  document.addEventListener("visibilitychange", resume, listener);
  window.addEventListener("focus", resume, listener);
  // Some WebViews restore the page without visibility or focus events. If the
  // callback went missing, resubscribe without analyzing the same frame as new.
  current.healthCheck = setInterval(() => {
    if (session !== current || document.hidden || track.muted || track.readyState !== "live") return;
    if (performance.now() - lastVideoFrame < 2000) return;
    requestNext();
    measuredAt = performance.now();
    frames = fps = 0;
    status("새 화면 대기 중 · 영상이 멈췄다면 원본 탭이나 창에서 재생 상태를 확인하세요.");
  }, 1500);
  track.onmute = stalled;
  track.onunmute = resume;
  // A completely still tab can stop sending video frames. Recheck duration on the
  // same image without counting duplicate flashes or inflating measured frame rate.
  let lastVideoFrame = performance.now();
  let lastFlash = { active: false, opacity: detector.opacity };
  function checkStill() {
    if (session !== current || track.muted) return;
    const now = performance.now();
    if (source.readyState < 2 || !source.videoWidth) {
      stalled();
      return;
    }
    draw(now, null);
  }
  function draw(now, metadata) {
    if (session !== current) return;
    try {
      if (track.readyState === "ended") return stopLive("공유가 종료되었습니다.");
      if (track.muted || !source.videoWidth) {
        stalled();
      } else {
        const scale = Math.min(1, 1920 / source.videoWidth, 1080 / source.videoHeight);
        const w = Math.max(1, Math.round(source.videoWidth * scale));
        const h = Math.max(1, Math.round(source.videoHeight * scale));
        if (frame.canvas.width !== w || frame.canvas.height !== h) {
          pattern = null;
          adaptive = new AdaptiveMask();
          detector = new LiveDetector();
          lastFlash = { active: false, opacity: detector.opacity };
          frame.canvas.width = output.width = w;
          frame.canvas.height = output.height = h;
        }
        // A private snapshot keeps analysis and display on the same frame even under load.
        frame.drawImage(source, 0, 0, w, h);
        sample.drawImage(frame.canvas, 0, 0, width, height);
        if (metadata) {
          lastVideoFrame = now;
          lastFlash = detector.analyze(sample.getImageData(0, 0, width, height).data, metadata.mediaTime * 1000);
        }
        // Still tabs stop delivering frames. Release transient corrections while
        // continuing to check the duration of a stationary pattern.
        const result = !metadata && now - lastVideoFrame > 650
          ? { events: 0, opacity: new Float32Array(columns * rows) }
          : lastFlash;
        pattern ??= new LivePatternDetector(w / h);
        const time = now;
        if (metadata || pattern.due(time)) {
          spatial.drawImage(frame.canvas, 0, 0, patternWidth, patternHeight);
          pattern.analyze(spatial.getImageData(0, 0, patternWidth, patternHeight).data, time);
        }
        const dimming = adaptive.apply(result, pattern, pixels.data, time);
        // Measure the untouched frame first so the correction cannot feed back into detection.
        if (result.redAmount > 0) {
          const image = frame.getImageData(0, 0, w, h);
          reduceRed(image.data, result.redAmount, result.redFlash);
          frame.putImageData(image, 0, 0);
        }
        if (dimming) {
          mask.putImageData(pixels, 0, 0);
          frame.drawImage(mask.canvas, 0, 0, w, h);
        }
        preview.drawImage(frame.canvas, 0, 0);
        if (metadata) frames++;
        if (now - measuredAt >= 1000) {
          fps = Math.round(frames * 1000 / (now - measuredAt));
          measuredAt = now;
          frames = 0;
        }
        const flags = [result.lightFlash && "밝기 점멸", result.redFlash && "적색 점멸", pattern.label].filter(Boolean);
        const mode = dimming || result.redAmount > 0 ? "자동 감광 중" : "분석 중";
        const rate = metadata ? fps && fps + " fps" : "화면 변화 대기";
        const warning = metadata && fps && fps < 15 && "낮은 프레임률로 위험을 놓칠 수 있음";
        status([mode, ...flags, rate, warning].filter(Boolean).join(" · "));
        clearTimeout(current.watchdog);
        if (now - lastVideoFrame < 1100) current.watchdog = setTimeout(checkStill, 100);
      }
      if (metadata) current.callback = source.requestVideoFrameCallback(draw);
    } catch {
      stopLive("화면을 처리할 수 없어 공유를 종료했습니다.");
    }
  }
  resume();
}

export async function startLive() {
  stopLive();
  const container = byId("youtube-frame");
  container.replaceChildren();
  const source = document.createElement("video");
  if (!window.isSecureContext || !navigator.mediaDevices?.getDisplayMedia || !source.requestVideoFrameCallback) {
    stopLive(desktop
      ? "창 공유를 사용할 수 없습니다. Microsoft Edge WebView2를 업데이트해 주세요."
      : "PC용 Chrome 또는 Edge에서 localhost나 HTTPS로 열어 주세요.");
    return;
  }
  const output = document.createElement("canvas");
  output.setAttribute("aria-label", "루미에서 감광한 공유 화면");
  const current = session = { source, output };
  byId("live-start").hidden = true;
  byId("live-stop").hidden = false;
  byId("live-status").hidden = false;
  status(desktop
    ? "영상을 재생 중인 창을 선택하세요. 주소창과 다른 탭으로 전환한 화면도 포함됩니다."
    : "공유할 영상 탭을 선택해 주세요.");
  try {
    setWindowCapture(true);
    const controller = window.CaptureController?.prototype.setFocusBehavior ? new CaptureController() : null;
    controller?.setFocusBehavior("no-focus-change");
    const stream = await navigator.mediaDevices.getDisplayMedia({
      ...(controller ? { controller } : {}),
      video: { displaySurface: surfaceType, frameRate: { ideal: 30, max: 30 } },
      audio: false, selfBrowserSurface: "exclude", surfaceSwitching: "exclude",
      monitorTypeSurfaces: "exclude",
    });
    if (session !== current) {
      stream.getTracks().forEach((track) => track.stop());
      return;
    }
    const track = stream.getVideoTracks()[0];
    if (track?.getSettings().displaySurface !== surfaceType) {
      stream.getTracks().forEach((item) => item.stop());
      stopLive(desktop
        ? "영상이 재생되는 창 하나를 선택하세요. 전체 화면은 공유할 수 없습니다."
        : "탭만 공유할 수 있습니다. 창이나 전체 화면 대신 영상 탭을 선택하세요.");
      return;
    }
    current.stream = stream;
    track.onended = () => {
      if (session === current) stopLive("공유가 종료되었습니다.");
    };
    source.muted = true;
    source.playsInline = true;
    source.srcObject = stream;
    status("첫 화면을 분석하고 있습니다.");
    current.watchdog = setTimeout(() => {
      if (session === current) stopLive("영상이 들어오지 않습니다. 원본을 재생한 뒤 다시 공유하세요.");
    }, 12000);
    await source.play();
    clearTimeout(current.watchdog);
    if (session !== current) return;
    output.ondblclick = toggleLiveFullscreen;
    output.setAttribute("aria-keyshortcuts", "F");
    container.append(output);
    byId("live-full").hidden = !document.fullscreenEnabled;
    renderFrames(current, track);
  } catch (error) {
    if (session !== current) return;
    stopLive(["NotAllowedError", "AbortError"].includes(error.name)
      ? "공유를 취소했거나 권한이 없습니다. 다시 선택할 수 있습니다."
      : "공유를 시작할 수 없습니다. 화면 공유 권한을 확인하세요.");
  }
}

export function bindLive() {
  const share = byId("youtube-share");
  share.querySelector("span").textContent = shareLabel;
  share.title = desktop
    ? "선택한 창 전체를 실시간 감광합니다. 주소창과 전환한 탭도 보입니다."
    : "탭 공유로 실시간 감광";
  byId("live-start").textContent = desktop ? "공유할 창 선택" : "공유할 탭 선택";
  if (desktop) {
    byId("youtube-view").setAttribute("aria-label", "창 공유 및 YouTube 재생");
    byId("live-scope-note").textContent = "선택한 창 전체가 루미에 표시됩니다. 주소창과 다른 탭으로 전환한 화면도 포함되므로 영상 전용 창을 권장합니다. 재생과 소리는 원본 창에서 제어하세요.";
  }
  byId("live-start").onclick = startLive;
  byId("live-stop").onclick = () => stopLive("공유를 종료했습니다.");
  const frame = byId("youtube-frame");
  const full = byId("live-full");
  const controls = full.parentElement;
  let hideTimer;
  function revealControls() {
    if (document.fullscreenElement !== frame) return;
    frame.classList.remove("controls-hidden");
    clearTimeout(hideTimer);
    hideTimer = setTimeout(() => frame.classList.add("controls-hidden"), 2400);
  }
  full.onclick = toggleLiveFullscreen;
  frame.addEventListener("pointermove", revealControls);
  frame.addEventListener("pointerdown", revealControls);
  document.addEventListener("fullscreenchange", () => {
    if (document.fullscreenElement === frame) {
      frame.append(full);
      full.textContent = "전체 화면 종료";
      revealControls();
    } else if (full.parentElement !== controls) {
      clearTimeout(hideTimer);
      frame.classList.remove("controls-hidden");
      controls.prepend(full);
      full.textContent = "전체 화면";
    }
  });
  document.addEventListener("keydown", (event) => {
    if (!session?.output.isConnected || event.altKey || event.ctrlKey || event.metaKey ||
        event.target.closest("input,textarea,select,[contenteditable]")) return;
    if (event.key.toLowerCase() !== "f" && !(event.key === "Escape" && document.fullscreenElement === frame)) return;
    event.preventDefault();
    event.stopImmediatePropagation();
    if (!event.repeat) toggleLiveFullscreen();
  }, true);
  window.addEventListener("pagehide", () => stopLive());
}
