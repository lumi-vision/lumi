"use strict";
// M8 (spec 05 §4.1, A01): what one chatbot answer shows, from the /api/hazard-chat response
// (server/hazard_chat.py, root MCP ask_hazard_question). No DOM here, so a new UI can reuse it as is.
// Order: a small heading (engine · the result answered from · scope) → notices (no detection is not safety,
// overlapping types, corrected view) → the answer → "확인하기 어려운 항목" (evidence that is missing or could not be
// computed; never made up) → why no AI answer was made (key missing, daily limit, timeout) → sources (title always,
// link only for web pages).
const CHAT_SCOPE_LABELS = {segment: "이 구간", video: "영상 전체", type: "위험 유형 설명", no_result: "분석 결과 미선택"};

function chatIsText(value) {
  return typeof value === "string" && value.trim() !== "";
}

function chatSafeHref(value) {
  if (!chatIsText(value)) return null;
  try {
    const url = new URL(value);
    return ["https:", "http:"].includes(url.protocol) ? url.href : null;
  } catch {
    return null;
  }
}

function chatReplyView(response) {
  const value = response && typeof response === "object" ? response : {};
  const error = value.mode === "error" || Boolean(value.error);
  const list = (items) => (Array.isArray(items) ? items : []);
  const generationError = chatIsText(value.generation_error) ? value.generation_error.trim() : "";
  const fallback = !error && (value.mode === "fallback" || generationError)
    ? "AI 답변을 만들지 못해 검색한 근거로만 정리했어요" + (generationError ? " (" + generationError + ")" : "") + "."
    : null;
  return {
    heading: error ? "" : [value.engine, value.result?.label, CHAT_SCOPE_LABELS[value.scope]].filter(chatIsText).join(" · "),
    notices: list(value.notices).filter(chatIsText),
    text: chatIsText(value.text) ? value.text : "답을 받지 못했어요.",
    error,
    unavailable: list(value.unavailable)
      .filter(item => item && chatIsText(item.item) && chatIsText(item.reason))
      .map(item => item.item + ": " + item.reason),
    fallback,
    sources: list(value.sources)
      .filter(source => source && chatIsText(source.title))
      .map(source => ({title: source.title, href: chatSafeHref(source.url)})),
  };
}
