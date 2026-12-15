const formats = {
  "video/mp4": "mp4",
  "video/x-m4v": "m4v",
  "video/quicktime": "mov",
  "video/webm": "webm",
};

export function fileAddress(input) {
  let url;
  try {
    url = new URL(input.trim());
  } catch {
    throw Error("영상 파일의 전체 주소를 입력해 주세요.");
  }
  if (!["https:", "http:"].includes(url.protocol) || url.username || url.password)
    throw Error("로그인 정보가 없는 HTTP 또는 HTTPS 주소를 입력해 주세요.");
  url.hash = "";
  return url;
}

function fileName(url, type) {
  let name = url.pathname.split("/").pop();
  try { name = decodeURIComponent(name); } catch {}
  name = name.replace(/[\\/:*?"<>|\x00-\x1f]/g, "_").trim();
  if (/\.(mp4|webm|mov|m4v)$/i.test(name)) return name;
  return "영상." + (formats[type] || "mp4");
}

// Fetch in the browser. The server only receives an ordinary upload, never
// a remote URL, signed query string, or credentials from the source site.
export async function fetchVideo(input, limitMB, progress) {
  const url = fileAddress(input);
  const limit = limitMB * 1048576;
  const tooLarge = () => Error("영상은 " + limitMB + " MB까지 가져올 수 있습니다.");
  const invalid = () => Error("영상 파일을 찾지 못했습니다. MP4, WebM, MOV, M4V 파일의 직접 링크를 입력해 주세요.");
  const response = await fetch(url, {
    credentials: "omit", referrerPolicy: "no-referrer", cache: "no-store",
  });
  const type = (response.headers.get("content-type") || "").split(";")[0].trim().toLowerCase();
  const size = Number(response.headers.get("content-length"));
  if (!response.body || response.status !== 200) {
    await response.body?.cancel();
    throw Error("영상 요청에 실패했습니다. 주소와 접근 권한을 확인해 주세요. (" + response.status + ")");
  }
  const reader = response.body.getReader();
  let received = 0;
  const chunks = [];
  try {
    if (size > limit) throw tooLarge();
    if (type && !Object.hasOwn(formats, type) && type !== "application/octet-stream") throw invalid();
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      received += value.byteLength;
      if (received > limit) throw tooLarge();
      chunks.push(value);
      progress(received, size);
    }
  } finally {
    await reader.cancel().catch(() => {});
  }
  const blob = new Blob(chunks);
  const header = new Uint8Array(await blob.slice(0, 12).arrayBuffer());
  const webm = header[0] === 0x1a && header[1] === 0x45 && header[2] === 0xdf && header[3] === 0xa3;
  const box = String.fromCharCode(...header.slice(4, 8));
  if (header.length < 12 || (!webm && !["ftyp", "moov", "mdat", "wide", "free"].includes(box))) throw invalid();
  const mime = webm ? "video/webm" : type === "video/quicktime" ? type : "video/mp4";
  return new File([blob], fileName(url, mime), { type: mime });
}
