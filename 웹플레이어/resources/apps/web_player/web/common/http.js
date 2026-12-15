async function api(path, options = {}) {
  const r = await fetch(path, options);
  let body;
  try {
    body = await r.json();
  } catch {
    throw Error("서버 응답을 확인할 수 없습니다.");
  }
  if (!r.ok) throw Error(typeof body.detail === "string" ? body.detail : "요청을 처리하지 못했습니다.");
  return body;
}
function upload(path, file, fields = {}, progress = () => {}) {
  return new Promise((resolve, reject) => {
    const req = new XMLHttpRequest();
    req.open("POST", path);
    req.timeout = 20 * 60 * 1000;
    const form = new FormData();
    form.append("file", file);
    Object.entries(fields).forEach(([k, v]) => form.append(k, v));
    req.upload.onprogress = (e) => {
      if (e.lengthComputable) progress(Math.round((e.loaded / e.total) * 100));
    };
    req.onerror = () => reject(Error("파일 전송이 중단되었습니다."));
    req.ontimeout = () => reject(Error("업로드 시간이 초과되었습니다."));
    req.onload = () => {
      try {
        const result = JSON.parse(req.responseText);
        if (req.status >= 200 && req.status < 300) resolve(result);
        else reject(Error(typeof result.detail === "string" ? result.detail : "파일을 저장하지 못했습니다."));
      } catch {
        reject(Error("서버 응답을 확인할 수 없습니다."));
      }
    };
    req.send(form);
  });
}

export { api, upload };
