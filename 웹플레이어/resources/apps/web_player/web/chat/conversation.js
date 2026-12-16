import { chosenJob } from "../analysis/model.js";
import { api } from "../common/http.js";
import { state } from "../common/state.js";
import { $, el, formatTime, video } from "../common/ui.js";

const chat = {
  log: $("chat-log"),
  model: $("chat-model"),
  intro: $("chat-intro"),
  form: $("chat-form"),
  question: $("chat-question"),
  send: $("chat-send"),
  status: $("chat-status"),
  conversations: new Map(),
  active: null,
};

function selectedConversation() {
  const id = state.current?.id ?? null;
  if (!chat.conversations.has(id)) {
    chat.conversations.set(id, {
      turns: [],
      draft: "",
      draftContext: null,
      topics: new Map(),
      pending: false,
    });
  }
  return chat.conversations.get(id);
}

// An automatic default in the player is not a choice for a new conversation.
chat.model.onchange = () => {
  const select = $("model-select");
  select.value = chat.model.value;
  select.dispatchEvent(new Event("change", { bubbles: true }));
};
$("model-select").addEventListener("change", (event) => {
  selectedConversation().modelId = event.target.value;
});

function selectRiskMarker(range, position) {
  if (!state.current || !state.config.hazard_chat_configured) return;

  const active = range.entries.filter((entry) => entry.start <= position && position < entry.end);
  const view =
    state.view === "compare"
      ? active.some((entry) => entry.view === "original")
        ? "original"
        : "result"
      : state.view;
  const entries = active.filter((entry) => !entry.view || entry.view === view);
  if (!entries.length) return;

  const start = Math.max(...entries.map((entry) => entry.start));
  const end = Math.min(video.duration, ...entries.map((entry) => entry.end));
  const risks = [
    ...new Set(
      entries.map((entry) => (entry.view ? entry.risk.replace(/^(원본|보정본) /u, "") : entry.risk)),
    ),
  ];
  const names = risks.slice(0, 5).join(" · ") + (risks.length > 5 ? " 등" : "");
  const viewLabel = view === "result" ? "보정본" : "원본";
  const conversation = selectedConversation();
  conversation.draft =
    viewLabel +
    " " +
    start.toFixed(2) +
    "–" +
    end.toFixed(2) +
    "초에서 ‘" +
    names +
    "’ 판정이 나온 이유는 무엇인가요? 검출 근거를 알려주세요.";
  chat.question.value = conversation.draft;
  conversation.draftContext = {
    videoId: state.current.id,
    videoName: state.current.name,
    modelId: state.modelId,
    position,
    view,
    jobId: chosenJob()?.id,
  };
  updateChatControls();
  if (!chat.question.disabled) chat.question.focus();
}

function updateChatControls() {
  const conversation = selectedConversation();
  const job = chosenJob();
  const draft = conversation.draftContext;
  if (draft && (draft.modelId !== state.modelId || draft.jobId !== job?.id)) {
    conversation.draftContext = null;
    conversation.draft = "";
    chat.question.value = "";
  }
  const configured = Boolean(state.config.hazard_chat_configured);
  if (chat.model.options.length !== state.models.length + 1) {
    chat.model.options.length = 1;
    for (const model of state.models) chat.model.add(new Option(model.name, model.id));
  }
  chat.model.hidden = !configured || Boolean(job);
  chat.model.value = conversation.modelId === state.modelId ? state.modelId : "";
  chat.model.disabled = conversation.pending;
  const enabled = configured && !conversation.pending && Boolean(job || chat.model.value);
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
    ? "챗봇을 쓰려면 루트 MCP 서버 연결(LUMI_PIPELINE_MCP_URL)이 필요해요."
    : conversation.finishReply
      ? "답변을 표시하고 있어요."
      : conversation.pending
        ? "근거를 찾고 있어요."
        : "";
}

function appendChatTurn(conversation, turn, follow = true) {
  conversation.turns.push(turn);
  if (chat.active !== conversation) return;
  chat.intro.hidden = true;
  chat.log.append(turn);
  if (follow) chat.log.scrollTop = chat.log.scrollHeight;
}

function chatReply(response) {
  // What to show comes from chat-reply.js (no DOM there); this only draws it.
  const view = chatReplyView(response);
  const reply = el("div", "chat-turn chat-reply" + (view.error ? " chat-error" : ""));
  if (view.heading) reply.append(el("p", "chat-reply-heading", view.heading));
  for (const notice of view.notices) reply.append(el("p", "chat-notice", notice));
  reply.append(el("p", "chat-answer", view.text));
  if (response.full_text) {
    const full = el("details", "chat-details");
    full.append(el("summary", "", "전체 답변 보기"), el("p", "chat-answer", response.full_text));
    reply.append(full);
  }
  if (view.unavailable.length) {
    const items = el("ul");
    items.setAttribute("aria-label", "확인하기 어려운 항목");
    for (const line of view.unavailable) items.append(el("li", "", line));
    reply.append(el("p", "chat-sources-title", "확인하기 어려운 항목"), items);
  }
  if (view.fallback) reply.append(el("p", "chat-fallback", view.fallback));
  if (view.sources.length) {
    const sources = el("ul");
    sources.setAttribute("aria-label", "참고 자료");
    for (const source of view.sources) {
      const item = el("li");
      if (source.href) {
        const link = el("a", "", source.title);
        link.href = source.href;
        link.target = "_blank";
        link.rel = "noopener noreferrer";
        item.append(link);
      } else {
        item.append(el("span", "", source.title));
      }
      sources.append(item);
    }
    reply.append(el("p", "chat-sources-title", "참고 자료"), sources);
  }
  return reply;
}

function followingChat() {
  return chat.log.scrollHeight - chat.log.clientHeight - chat.log.scrollTop < 36;
}

async function displayChatReply(conversation, response) {
  const reply = chatReply(response);
  // A reply may start with a heading and notices (chat-reply.js); only the answer text is typed out.
  const body = reply.querySelector(".chat-answer") || reply.firstElementChild;
  const answer = body.textContent;
  if (
    !answer ||
    conversation !== chat.active ||
    document.hidden ||
    window.matchMedia("(prefers-reduced-motion: reduce)").matches ||
    !globalThis.Intl?.Segmenter
  ) {
    appendChatTurn(conversation, reply, followingChat());
    return;
  }

  const segments = Array.from(
    new Intl.Segmenter("ko", { granularity: "grapheme" }).segment(answer),
    (unit) => unit.segment,
  );
  const references = Array.from(reply.children).slice(Array.from(reply.children).indexOf(body) + 1);
  references.forEach((node) => node.remove());
  const text = document.createTextNode("");
  body.replaceChildren(text);
  reply.setAttribute("aria-busy", "true");
  reply.setAttribute("aria-atomic", "true");
  appendChatTurn(conversation, reply, followingChat());

  await new Promise((resolve) => {
    const started = performance.now();
    const interval = Math.min(24, 9000 / segments.length);
    let visible = 0,
      timer;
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
  const job = chosenJob();
  const modelId = job?.model_id || chat.model.value;
  if (!modelId) return;
  // The current model and job go along so a whole-video question ("이 영상 …") is answered from this job (M8).
  const payload = {
    question,
    video_id: state.current?.id ?? null,
    model_id: modelId,
    analysis_job_id: job?.id ?? null,
    previous_topic: conversation.topics.get(modelId) ?? null,
  };
  let label = question;
  if (context) {
    Object.assign(payload, {
      video_id: context.videoId,
      model_id: modelId,
      at_seconds: context.position,
      view: context.view,
      analysis_job_id: context.jobId ?? null,
    });
    const view = context.view === "result" ? "보정본" : "원본";
    label += "\n" + context.videoName + " · " + view + " " + formatTime(context.position);
  }
  appendChatTurn(conversation, el("p", "chat-turn chat-question", label));
  conversation.pending = true;
  updateChatControls();

  try {
    const response = await api("/api/hazard-chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (response.topic) conversation.topics.set(modelId, response.topic);
    else conversation.topics.delete(modelId);
    await displayChatReply(conversation, response);
  } catch (error) {
    appendChatTurn(conversation, chatReply({ text: error.message, mode: "error" }));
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
  if (!context && /(?<![가-힣])(?:이|현재|지금)\s*(?:장면|구간|부분|위치)|여기/u.test(question)) {
    if (!state.current) {
      chat.status.textContent = "먼저 영상을 선택해 주세요.";
      return;
    }
    context = {
      videoId: state.current.id,
      videoName: state.current.name,
      modelId: state.modelId,
      position: video.currentTime,
      view: state.view,
      jobId: chosenJob()?.id,
    };
  }
  chat.question.value = conversation.draft = "";
  conversation.draftContext = null;
  void sendChat(conversation, question, context);
};

function forgetConversation(id) {
  chat.conversations.delete(id);
}

export { forgetConversation, selectRiskMarker, updateChatControls };
