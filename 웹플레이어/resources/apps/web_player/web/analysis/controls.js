import {
  analysisMode,
  canShowResult,
  chosenModel,
  chosenResult,
  currentJobs,
  jobAnalysisMode,
  matchesHazardScope,
  modelDetails,
  resultVideoUrl,
  selectedHazardTypes,
  setAnalysisMode,
  supportedHazardTypes,
  supportsAnalysisModes,
} from "./model.js";
import { updateChatControls } from "../chat/conversation.js";
import { state } from "../common/state.js";
import { $, el } from "../common/ui.js";
import { updateDangerControls } from "../player/timeline.js";

const hazardOptions = $("analysis-hazard-options");
const allHazards = $("analysis-hazards-all");

function hazardGroups(model = chosenModel()) {
  return hazardOptionGroups(supportedHazardTypes(model), hazardDisplayTable(state.config, model));
}
function updateHazardOptions(model) {
  const types = supportedHazardTypes(model);
  const selected = selectedHazardTypes(model);
  $("analysis-hazards").hidden = !types.length;
  if (hazardOptions.dataset.modelId !== (model?.id || "")) {
    hazardOptions.dataset.modelId = model?.id || "";
    hazardOptions.replaceChildren();
    for (const group of hazardGroups(model)) {
      const label = el("label", "analysis-hazard-option");
      const input = el("input");
      input.name = "analysis-hazard";
      input.type = "checkbox";
      input.value = group.label;
      label.append(input, group.label);
      hazardOptions.append(label);
    }
  }
  allHazards.checked = types.length > 0 && types.length === selected.length;
  allHazards.indeterminate = selected.length > 0 && selected.length < types.length;
  allHazards.disabled = !model?.runnable;
  const groups = new Map(hazardGroups(model).map((group) => [group.label, group]));
  for (const input of hazardOptions.querySelectorAll("input")) {
    input.checked = (groups.get(input.value)?.own || []).every((type) => selected.includes(type));
    input.disabled = !model?.runnable;
  }
}

function updateControls() {
  updateChatControls();
  const model = chosenModel(),
    result = chosenResult(),
    has = Boolean(state.current);
  const modelName = model?.name || "모델 선택";
  $("active-model-name").textContent = modelName;
  const modelToggle = $("model-analysis-toggle");
  modelToggle.title = modelName + " · 분석 설정 열기";
  modelToggle.setAttribute("aria-label", modelToggle.title);
  const mode = analysisMode();
  const choices = $("analysis-mode");
  choices.hidden = !supportsAnalysisModes(model);
  choices.disabled = !model?.runnable;
  for (const choice of choices.querySelectorAll("input")) choice.checked = choice.value === mode;
  const active = currentJobs().some(
    (job) =>
      job.kind === "analysis" &&
      job.model_id === state.modelId &&
      jobAnalysisMode(job) === mode &&
      matchesHazardScope(job, model) &&
      ["queued", "running"].includes(job.status),
  );
  const needsHazards = supportedHazardTypes(model).length > 0 && selectedHazardTypes(model).length === 0;
  updateHazardOptions(model);
  const analysisHint = !model
    ? "사용 가능한 모델 없음"
    : !model.runnable
      ? "모델 실행 연결이 필요합니다"
      : needsHazards
        ? "검사할 위험 유형을 선택해 주세요."
        : "";
  const analyzeButton = $("menu-analyze");
  analyzeButton.disabled =
    !has || !model?.runnable || active || state.uploading || state.submittingAnalysis || needsHazards;
  analyzeButton.textContent = active || state.submittingAnalysis ? "분석 중" : "분석 시작";
  analyzeButton.title = analysisHint;
  {
    const hint = $("analyze-hint");
    hint.textContent = !has ? "영상을 불러오면 분석할 수 있습니다." : analysisHint;
    hint.hidden = !hint.textContent || active;
  }
  for (const b of document.querySelectorAll("[data-size]")) b.disabled = !has;
  $("model-format").textContent = model ? modelDetails(model) : "선택된 모델 없음";
  $("model-state").textContent = model ? (model.runnable ? "연결 설정됨" : "연결 대기") : "미선택";
  $("model-state").classList.toggle("ready", Boolean(model?.runnable));
  const viewHint = !has ? "영상을 먼저 불러오세요."
    : active ? "분석이 끝나면 결과를 확인할 수 있어요."
    : mode === "detect" ? "보정본까지 검증을 선택해 분석하세요."
    : result ? "재검사를 통과한 보정본이 없습니다."
    : "현재 설정으로 보정본까지 검증을 실행하세요.";
  document.querySelectorAll("[data-view]").forEach((b) => {
    b.disabled = b.dataset.view !== "original" && !canShowResult(result);
    if (b.dataset.view !== "original") b.title = b.disabled ? viewHint : "";
    b.classList.toggle("selected", b.dataset.view === state.view);
    b.setAttribute("aria-pressed", String(b.dataset.view === state.view));
  });
  updateDangerControls(result, model);
  const downloadUrl = resultVideoUrl(result);
  $("download-result").hidden = !downloadUrl;
  if (downloadUrl) {
    $("download-result").href = downloadUrl;
    $("download-result").download = (model?.name || "lumi") + "-result.mp4";
  }
}
function renderModels() {
  const select = $("model-select");
  const models = state.models;
  select.replaceChildren(...models.map((model) => new Option(model.name, model.id)));
  select.disabled = !models.length;
  if (!models.some((model) => model.id === state.preferredModel)) state.preferredModel = "";
  if (!models.some((model) => model.id === state.modelId))
    state.modelId = state.preferredModel || models[0]?.id || "";
  if (!models.length) select.append(new Option("사용 가능한 모델 없음", ""));
  select.value = state.modelId;
  updateControls();
}

function bindAnalysisControls(switchView) {
  allHazards.addEventListener("change", () => {
    state.hazardSelection.set(state.modelId, new Set(allHazards.checked ? supportedHazardTypes() : []));
    switchView("original");
  });
  hazardOptions.addEventListener("change", ({ target }) => {
    if (target.name !== "analysis-hazard") return;
    // The request keeps engine types: a checked option selects every engine type it shows.
    const groups = new Map(hazardGroups().map((group) => [group.label, group]));
    const choice = new Set();
    for (const input of hazardOptions.querySelectorAll("input")) {
      if (input.checked) for (const type of groups.get(input.value)?.types || []) choice.add(type);
    }
    state.hazardSelection.set(state.modelId, choice);
    switchView("original");
  });
  $("analysis-mode").addEventListener("change", (event) => {
    if (event.target.name !== "analysis-mode") return;
    setAnalysisMode(event.target.value);
    switchView("original");
  });
}

export { bindAnalysisControls, renderModels, updateControls };
