import { state } from "../common/state.js";
import { bytes } from "../common/ui.js";

function modelDetails(model) {
  if (model.id === "lumi-stft-1-1") return "STFT 공간 패턴 탐지 · 부분 감광";
  if (model.id === "lumi-partial-1-1") return "RegNet 공간 패턴 탐지 · 영역 분할 및 부분 감광";
  return model.builtin ? "프레임별 영역 보정" : model.format.toUpperCase() + " · " + bytes(model.size);
}
function chosenModel() {
  return state.models.find((m) => m.id === state.modelId);
}
function supportsAnalysisModes(model = chosenModel()) {
  return Boolean(state.config.lumi_analysis_modes) && ["b2", "reference"].includes(model?.format);
}
function analysisMode() {
  return supportsAnalysisModes() ? state.analysisMode : "verify";
}
function jobAnalysisMode(job) {
  return job?.analysis_mode || "verify";
}
function setAnalysisMode(mode) {
  state.selectedJobId = null;
  state.analysisMode = mode;
  try {
    localStorage.setItem("lumi-analysis-mode", mode);
  } catch {}
}
function supportedHazardTypes(model = chosenModel()) {
  return state.config.lumi_hazard_types?.[model?.id] || [];
}
function selectedHazardTypes(model = chosenModel()) {
  const supported = supportedHazardTypes(model);
  const choice = state.hazardSelection.get(model?.id);
  return choice ? supported.filter((type) => choice.has(type)) : supported;
}
function recordedHazardTypes(job, model = chosenModel()) {
  const types = job.hazard_types || supportedHazardTypes(model);
  if (model?.id !== "lumi-partial-1-1") return types;
  return [
    ...new Set(
      types.map((type) => (["정적 공간 패턴", "동적 공간 패턴"].includes(type) ? "공간 패턴" : type)),
    ),
  ];
}
function matchesHazardScope(job, model = chosenModel()) {
  const current = selectedHazardTypes(model);
  const recorded = recordedHazardTypes(job, model);
  return current.length === recorded.length && recorded.every((type) => current.includes(type));
}
function chosenJob() {
  const matches = (job) =>
    !job.history_hidden &&
    job.kind === "analysis" &&
    job.status === "completed" &&
    job.model_id === state.modelId &&
    job.video_id === state.current?.id &&
    jobAnalysisMode(job) === analysisMode() &&
    matchesHazardScope(job);
  const pinned = state.selectedJobId && state.jobs.find((job) => job.id === state.selectedJobId);
  return pinned && matches(pinned) ? pinned : state.jobs.find(matches);
}
function chosenResult() {
  return chosenJob()?.result;
}
function resultVideoUrl(result) {
  return result?.verified_strengths?.[0]?.url || result?.url;
}
function canShowResult(result) {
  return result?.kind === "regions" || (result?.kind === "video" && Boolean(resultVideoUrl(result)));
}

function currentJobs() {
  return state.jobs.filter(
    (job) =>
      job.video_id === state.current?.id && (job.kind !== "analysis" || job.model_id === state.modelId),
  );
}

try {
  state.preferredModel = localStorage.getItem("lumi-selected-model") || "";
} catch {}

function rememberModel(id) {
  state.selectedJobId = null;
  state.preferredModel = id;
  state.modelId = id;
  try {
    localStorage.setItem("lumi-selected-model", id);
  } catch {}
}

export {
  analysisMode,
  canShowResult,
  chosenJob,
  chosenModel,
  chosenResult,
  currentJobs,
  jobAnalysisMode,
  matchesHazardScope,
  modelDetails,
  recordedHazardTypes,
  rememberModel,
  resultVideoUrl,
  selectedHazardTypes,
  setAnalysisMode,
  supportedHazardTypes,
  supportsAnalysisModes,
};
