import { bindLive, shareLabel, startLive, stopLive } from "./live.js";
import { parseYouTubeLink } from "./youtube-link.js";
import { api } from "../common/http.js";
import { $, bytes } from "../common/ui.js";
import { state } from "../common/state.js";

function downloadVideo(address, signal, progress) {
  const worker = new Worker(new URL("../library/video-worker.js", import.meta.url), { type: "module" });
  return new Promise((resolve, reject) => {
    signal.onabort = () => reject(signal.reason);
    worker.onerror = () => reject(Error("링크 가져오기를 시작하지 못했습니다. 새로고침 후 다시 시도해 주세요."));
    worker.onmessage = ({ data }) => {
      if (data.file) resolve(data.file);
      else if (data.error) reject(Error(data.error));
      else progress(data.loaded, data.total);
    };
    worker.postMessage({ address, limit: state.config.video_limit_mb || 300 });
  }).finally(() => worker.terminate());
}

export function bindYouTube(showPage, importVideo) {
  const button = $("youtube-button");
  const dialog = $("youtube-dialog");
  const input = $("youtube-url");
  const error = $("youtube-error");
  const back = $("youtube-back");
  const external = $("youtube-external");
  const openTab = $("youtube-new-tab");
  const submit = $("link-submit");
  const note = $("youtube-note");
  const original = document.createElement("button");
  original.type = "button";
  original.className = "button secondary full";
  original.textContent = "YouTube 원본만 재생";
  original.style.marginTop = "8px";
  submit.after(original);
  let pending;
  bindLive();

  $("youtube-share").onclick = () => {
    external.removeAttribute("href");
    showPage("youtube");
    $("page-title").textContent = shareLabel;
    window.scrollTo(0, 0);
    startLive();
  };

  function update() {
    input.removeAttribute("aria-invalid");
    error.hidden = true;
    const link = parseYouTubeLink(input.value);
    if (link) openTab.href = link.watch;
    else openTab.removeAttribute("href");
    openTab.hidden = !link;
    original.hidden = !link;
    error.textContent = "";
    submit.textContent = "규칙 기반 탐지 모델로 분석·보정";
    note.textContent = link
      ? "YouTube 영상 전체를 보관함에 저장하고 규칙 기반 탐지 모델로 분석·보정합니다. 다운로드와 처리가 허용된 영상만 사용하세요."
      : "직접 다운로드가 허용된 MP4, WebM, MOV, M4V 파일을 보관함에 추가하고 전체 유형을 검사합니다. 보정 후 재검사까지 진행합니다.";
  }

  button.onclick = () => {
    input.value = "";
    update();
    dialog.showModal();
    input.focus();
  };
  $("youtube-cancel").onclick = () => dialog.close();
  dialog.onclose = () => {
    pending?.abort();
    input.value = "";
    openTab.removeAttribute("href");
  };
  input.oninput = update;
  original.onclick = () => {
    const link = parseYouTubeLink(input.value);
    if (!link || pending) return;
    const player = document.createElement("iframe");
    player.title = "YouTube 동영상 플레이어";
    player.referrerPolicy = "strict-origin-when-cross-origin";
    player.allow = "encrypted-media; picture-in-picture; fullscreen";
    player.allowFullscreen = true;
    player.src = link.embed;
    stopLive();
    external.href = link.watch;
    dialog.close();
    showPage("youtube");
    $("youtube-frame").replaceChildren(player);
    back.focus({ preventScroll: true });
    window.scrollTo(0, 0);
  };
  dialog.querySelector("form").onsubmit = async (event) => {
    event.preventDefault();
    if (pending) return;
    const link = parseYouTubeLink(input.value);
    update();
    let file, video;
    const controller = pending = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 20 * 60 * 1000);
    input.disabled = original.disabled = submit.disabled = true;
    note.textContent = "영상에 연결하는 중…";
    try {
      if (!state.models.some(model => model.id === "lumi-stft-1-1" && model.runnable))
        throw Error("규칙 기반 탐지 모델 연결을 확인한 후 다시 시도해 주세요.");
      if (link) {
        note.textContent = "YouTube에서 영상과 소리를 가져오는 중입니다. 닫으면 취소됩니다.";
        submit.textContent = "가져오는 중…";
        video = await api("/api/videos/youtube", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ video_id: new URL(link.watch).searchParams.get("v") }),
          signal: controller.signal,
        });
      } else {
        file = await downloadVideo(input.value, controller.signal, (loaded, total) => {
          note.textContent = "가져오는 중 · " + bytes(loaded) + (total ? " / " + bytes(total) : "");
        });
      }
      if (!dialog.open) return;
      controller.signal.throwIfAborted();
      dialog.close();
    } catch (e) {
      if (!dialog.open) return;
      update();
      error.textContent = controller.signal.aborted ? "가져오기 시간이 초과되었습니다."
        : e.message;
      error.hidden = false;
      input.setAttribute("aria-invalid", "true");
      return;
    } finally {
      clearTimeout(timeout);
      pending = null;
      input.disabled = original.disabled = submit.disabled = false;
      if (dialog.open) input.focus();
    }
    await importVideo({ file, video });
  };
  back.onclick = () => {
    const fromTab = !external.hasAttribute("href");
    showPage("player");
    (fromTab ? $("youtube-share") : button).focus();
  };
}
