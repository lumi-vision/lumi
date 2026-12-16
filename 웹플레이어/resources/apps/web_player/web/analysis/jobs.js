import { renderModels, updateControls } from "./controls.js";
import {
  analysisMode,
  canShowResult,
  chosenJob,
  chosenResult,
  currentJobs,
  jobAnalysisMode,
  matchesHazardScope,
  recordedHazardTypes,
  rememberModel,
  selectedHazardTypes,
  setAnalysisMode,
  supportedHazardTypes,
  supportsAnalysisModes,
} from "./model.js";
import { api } from "../common/http.js";
import { state } from "../common/state.js";
import { $, el, icon, toast } from "../common/ui.js";
import { switchView } from "../player/playback.js";

function formatElapsed(seconds) {
  const total = Math.max(0, Math.floor(seconds));
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor(total / 60) % 60;
  const parts = [];
  if (hours) parts.push(hours + "시간");
  if (minutes) parts.push(minutes + "분");
  parts.push((total % 60) + "초");
  return parts.join(" ");
}

function jobTimeText(job, now) {
  const queued = job.status === "queued";
  const running = job.status === "running";
  const from = Date.parse(queued ? job.created_at : job.started_at || job.created_at);
  const to = queued || running ? now : Date.parse(job.updated_at || job.created_at);
  if (!Number.isFinite(from) || !Number.isFinite(to)) return "";

  const label = queued ? "대기" : running ? "경과" : "소요";
  const elapsed = label + " " + formatElapsed((to - from) / 1000);
  if (!running) return elapsed;

  const remaining = Math.ceil((Date.parse(job.estimated_finish_at) - now) / 1000);
  return elapsed + " · " + (remaining > 0 ? "약 " + formatElapsed(remaining) + " 남음" : "예상 계산 중");
}

function jobProgress(job, title, now) {
  const working = job.status === "queued" || job.status === "running";
  const percent =
    job.status === "completed"
      ? 100
      : Number.isInteger(job.progress)
        ? Math.max(0, Math.min(99, job.progress))
        : job.status === "queued"
          ? 0
          : null;
  const timing = jobTimeText(job, now);
  if (!working && percent === null && !timing) return null;

  const gauge = el("div", "job-progress");
  if (working || percent !== null) {
    const bar = el("progress");
    bar.max = 100;
    bar.setAttribute("aria-label", title + " 진행률");
    gauge.append(bar);
    if (percent !== null) {
      bar.value = percent;
      gauge.append(el("span", "job-progress-value", percent + "%"));
    }
  }
  if (timing) gauge.append(el("span", "job-progress-time", timing));
  return gauge;
}

function removableHistory(job) {
  return !job.history_hidden && ["completed", "failed", "cancelled"].includes(job.status);
}

async function clearHistory(jobs, confirmAll = false) {
  const item = state.current;
  if (!item || !jobs.length) return;
  const target = confirmAll ? "종료된 처리 내역 " + jobs.length + "건" : "선택한 처리 내역";
  if (
    !window.confirm(item.name + "의 " + target + "과 연결된 결과 파일을 삭제할까요? 원본 영상은 보관됩니다.")
  )
    return;
  if (state.view !== "original" && jobs.some((job) => job.id === chosenJob()?.id)) switchView("original");
  try {
    await api("/api/videos/" + encodeURIComponent(item.id) + "/history/clear", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(jobs.map((job) => job.id)),
    });
    if (state.current?.id === item.id) await refreshJobs();
  } catch (error) {
    toast(error.message, true);
  }
}

$("clear-job-history").onclick = () => clearHistory(currentJobs().filter(removableHistory), true);

function renderJobs() {
  const list = $("jobs-list"),
    jobs = currentJobs().filter((job) => !job.history_hidden);
  const scroll = list.scrollTop;
  const renderedAt = Date.now();
  const focused = list.contains(document.activeElement) ? document.activeElement.dataset.jobAction : null;
  let restoreFocus = null;
  list.replaceChildren();
  $("job-count").textContent = jobs.length;
  $("clear-job-history").disabled = !jobs.some(removableHistory);
  if (!jobs.length) {
    const empty = el("div", "jobs-empty");
    empty.innerHTML = icon("clock");
    empty.append(el("span", "", "처리 내역이 없습니다"));
    list.append(empty);
    return;
  }

  for (const job of jobs) {
    const row = el("div", "job-item");
    const working = job.status === "queued" || job.status === "running";
    const completed = job.status === "completed";
    const failed = job.status === "failed";
    const kind = completed ? "complete" : failed ? "failed" : "";
    const symbol = el("span", job.status === "running" ? "spinner" : "job-icon " + kind);
    if (job.status !== "running")
      symbol.innerHTML = icon(completed ? "check" : job.status === "queued" ? "clock" : "close");
    const model = state.models.find((item) => item.id === job.model_id);
    const title = jobTitle(job, model);
    const info = el("div", "job-info");
    info.append(el("strong", "", title), el("small", "", failed && job.error ? job.error : job.stage));
    const phases = jobProgressSummary(job); // job-progress.js: "보정 70% · 장면 설명 40%"
    if (phases) {
      const line = el("small", "job-phases", phases);
      line.title = jobProgressTitle(job);
      info.append(line);
    }
    const gauge = jobProgress(job, title, renderedAt);
    if (gauge) info.append(gauge);
    row.append(symbol, info);

    let action;
    if (working) {
      action = el("button", "", "취소");
      action.onclick = async () => {
        try {
          await api("/api/jobs/" + job.id + "/cancel", { method: "POST" });
          await refreshJobs();
        } catch (error) {
          toast(error.message, true);
        }
      };
    } else if (failed) {
      row.title = job.error;
      action = el("button", "", "확인");
      action.onclick = () => toast(job.error, true);
    } else if (completed && job.kind === "analysis" && model) {
      action = el("button", "", "보기");
      action.onclick = () => {
        rememberModel(job.model_id);
        if (supportsAnalysisModes()) setAnalysisMode(jobAnalysisMode(job));
        state.hazardSelection.set(state.modelId, new Set(recordedHazardTypes(job)));
        state.selectedJobId = job.id;
        renderModels();
        switchView(canShowResult(chosenResult()) ? "result" : "original");
      };
    }
    if (action) {
      action.type = "button";
      action.dataset.jobAction = job.id + ":" + action.textContent;
      if (action.dataset.jobAction === focused) restoreFocus = action;
      row.append(action);
    }
    if (removableHistory(job)) {
      const remove = el("button", "job-delete");
      remove.type = "button";
      remove.title = title + " 처리 내역 삭제";
      remove.setAttribute("aria-label", remove.title);
      remove.innerHTML = icon("trash");
      remove.dataset.jobAction = job.id + ":delete";
      if (remove.dataset.jobAction === focused) restoreFocus = remove;
      remove.onclick = () => clearHistory([job]);
      row.append(remove);
    }
    list.append(row);
  }

  list.scrollTop = scroll;
  restoreFocus?.focus({ preventScroll: true });
}

async function refreshJobs(openingModel = null) {
  if (!state.current) return;
  const id = state.current.id,
    version = state.version;
  try {
    const jobs = await api("/api/jobs?video_id=" + encodeURIComponent(id));
    if (version !== state.version) return;
    state.jobs = jobs;
    if (state.selectedJobId && !jobs.some((job) => job.id === state.selectedJobId && !job.history_hidden)) {
      state.selectedJobId = null;
    }
    if (!state.preferredModel && openingModel === state.modelId) {
      const saved = jobs.find(
        (job) =>
          !job.history_hidden &&
          job.kind === "analysis" &&
          job.status === "completed" &&
          state.models.some(
            (model) =>
              model.id === job.model_id &&
              (supportsAnalysisModes(model) ? state.analysisMode : "verify") === jobAnalysisMode(job) &&
              matchesHazardScope(job, model),
          ),
      );
      if (saved) {
        state.modelId = saved.model_id;
        renderModels();
      }
    }
    renderJobs();
    updateControls();
    if (state.view !== "original") switchView(canShowResult(chosenResult()) ? state.view : "original");
    if (jobs.some(jobIsActive) && !state.polling) {
      state.polling = true;
      setTimeout(async () => {
        state.polling = false;
        await refreshJobs();
      }, 1500);
    }
  } catch (e) {
    toast(e.message, true);
  }
}

async function startAnalysis() {
  if (!state.current || $("menu-analyze").disabled) return;
  const body = {
    video_id: state.current.id,
    model_id: state.modelId,
    kind: "analysis",
    analysis_mode: analysisMode(),
  };
  const selected = selectedHazardTypes();
  if (selected.length && selected.length < supportedHazardTypes().length) body.hazard_types = selected;
  rememberModel(state.modelId);
  state.submittingAnalysis = true;
  updateControls();
  try {
    await api("/api/jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    $("model-analysis-menu").hidePopover();
    toast("분석을 시작합니다.");
    await refreshJobs();
  } catch (error) {
    toast(error.message, true);
  } finally {
    state.submittingAnalysis = false;
    updateControls();
  }
}

export { refreshJobs, renderJobs, startAnalysis };
