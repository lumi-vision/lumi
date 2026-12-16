"use strict";
// M5 (spec 04 §2.3, 02 §2): name the engine a result comes from in the job list, the result status and the
// skip caption tooltip. Only the built-in LUMI engines (1.0, 1.1; format "b2", never an upload) judge hazards. Any
// other model is experimental: its result says so and gets no scene explanation (V05).
const EXPERIMENTAL_LABEL = "실험 모델 결과";

function isLumiEngine(model) {
  return model?.format === "b2";
}

function engineLabel(model) {
  if (!model) return "";
  return isLumiEngine(model) ? model.name : EXPERIMENTAL_LABEL;
}

// V02: hazard types the job's LUMI engine does not check at all, such as 동적 공간 패턴 for 1.0. They are shown as
// "검사하지 않음", never as "검출 안 됨". Types the viewer left out of a selection are named by the scope instead.
function uncheckedHazardTypes(model, config) {
  const all = config?.hazard_types, supported = config?.lumi_hazard_types?.[model?.id];
  if (!isLumiEngine(model) || !Array.isArray(all) || !Array.isArray(supported)) return [];
  const table = hazardDisplayTable(config, model);
  const checked = new Set(displayHazardTypes(supported, table));
  return displayHazardTypes(all, table).filter(type => !checked.has(type));
}

function jobTitle(job, model) {
  if (job.kind === "subtitles") return "자막";
  if (!model) return "영상 분석";
  if (!isLumiEngine(model)) return model.name + " · " + EXPERIMENTAL_LABEL;
  return model.name + ((job.analysis_mode || "verify") === "detect" ? " · 원본 검사" : " · 보정 검증");
}

// The result status beside the view buttons: engine, selected scope, outcome, then the types the engine never
// checks. `title` lists what was and was not checked.
function resultStatus(job, model, config) {
  const result = job?.result;
  if (!result) return {text: "", title: ""};
  const types = job.hazard_types || [];
  const table = typeof hazardDisplayTable === "function" ? hazardDisplayTable(config, model) : {};
  const show = list => typeof displayHazardTypes === "function" ? displayHazardTypes(list, table) : list;
  const explain = type => typeof explainHazardType === "function" ? explainHazardType(type, table) : type;
  const shownTypes = show(types);
  const scope = shownTypes.length === 1 ? shownTypes[0] : shownTypes.length ? "선택 " + shownTypes.length + "유형" : "";
  let outcome = "";
  if (result.kind === "detection") {
    outcome = (job.analysis_mode || "verify") === "detect" ? "원본 검사 완료" : "재검사를 통과한 보정본 없음";
  } else if (result.kind === "video" && scope) {
    outcome = "재검사 통과";
  } else if (result.verified_strengths?.[0]?.reduction_percent === 0 && result.danger_segments?.length === 0) {
    outcome = "원본에서 위험 미검출 · 감광 0%";
  }
  const unchecked = uncheckedHazardTypes(model, config).map(explain);
  const skipped = unchecked.length ? unchecked.join(", ") + " 검사하지 않음" : "";
  const checked = types.length ? types : config?.lumi_hazard_types?.[model?.id] || [];
  const title = !model ? "" : !isLumiEngine(model)
    ? "판정 권한이 없는 실험 모델의 결과예요. 장면 설명을 만들지 않아요."
    : [checked.length ? "검사한 유형: " + show(checked).join(" · ") : "",
       unchecked.length ? model.name + "은 " + unchecked.join(", ") + " 유형을 검사하지 않아요." : ""]
      .filter(Boolean).join("\n");
  return {text: [engineLabel(model), scope, outcome, skipped].filter(Boolean).join(" · "), title};
}

// Prefix of the risk timeline labels ("규칙 기반 탐지 모델 원본 위험 구간 3개"); experimental results get none.
function dangerViewPrefix(model) {
  return isLumiEngine(model) ? model.name + " " : "";
}

// Tooltip of the skip caption: which engine judged the skipped range.
function skipCaptionTitle(model) {
  if (!model) return "";
  return isLumiEngine(model) ? model.name + " 분석 결과" : EXPERIMENTAL_LABEL;
}
