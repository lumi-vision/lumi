import { fetchVideo } from "./video-link.js";

self.onmessage = async ({ data: { address, limit } }) => {
  try {
    const file = await fetchVideo(address, limit, (loaded, total) => {
      self.postMessage({ loaded, total });
    });
    self.postMessage({ file });
  } catch (error) {
    self.postMessage({
      error: error instanceof TypeError
        ? "브라우저가 파일을 읽지 못했습니다. 외부 접근 허용(CORS)을 확인하거나 ‘영상 추가’를 이용하세요."
        : error.message,
    });
  }
};
