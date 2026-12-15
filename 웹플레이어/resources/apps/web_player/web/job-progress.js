"use strict";
// M6 (spec 04 §2.2, W04): text of a job's two progress tracks from the `phases` the job API reports
// (server/job_progress.py). The LUMI run and the scene explanation are shown separately ("보정 70% · 장면 설명 40%"),
// a job is playable once the LUMI run has finished, and a failed or unreachable explanation reads "장면 설명 없음"
// without touching the LUMI track. A detect-only job has no correction: its LUMI track reads "원본 검사".
const EXPLANATION_STAGE_LABELS = {
  queued: "대기", probe: "영상 확인", detecting: "위험 구간 확인", scenes: "장면 전환 찾기",
  evidence: "근거 수집", agent: "근거 보강", warning: "자막 정리", completed: "완료",
};
const EXPLANATION_ACTIVE = ["waiting", "queued", "running"];

function lumiTrackName(lumi) {
  return lumi.mode === "detect" ? "원본 검사" : "보정";
}

function lumiProgressText(lumi) {
  const name = lumiTrackName(lumi);
  if (lumi.state === "queued") return name + " 대기";
  if (lumi.state === "running") return Number.isInteger(lumi.percent) ? name + " " + lumi.percent + "%" : name + " 중";
  if (lumi.state === "completed") return name + " 완료";
  return lumi.state === "cancelled" ? name + " 취소" : name + " 실패";
}

function explanationProgressText(explanation) {
  const state = explanation?.state;
  if (state === "waiting" || state === "queued") return "장면 설명 대기";
  if (state === "running") {
    return Number.isInteger(explanation.percent) ? "장면 설명 " + explanation.percent + "%" : "장면 설명 중";
  }
  if (state === "completed") return "장면 설명 완료";
  return "장면 설명 없음";  // off, failed, cancelled: skipping and playback are not affected
}

// One line under the job title. While the LUMI run works: both tracks. Once it finished: "재생 가능" and the
// explanation. A failed or cancelled job, subtitles and experimental models get no line (their stage says it).
function jobProgressSummary(job) {
  const phases = job?.phases;
  if (!phases || job.status === "failed" || job.status === "cancelled") return "";
  const first = phases.playable ? "재생 가능" : lumiProgressText(phases.lumi);
  return first + " · " + explanationProgressText(phases.explanation);
}

// Tooltip of that line: the LUMI stage as the engine reports it and the explanation step.
function jobProgressTitle(job) {
  const phases = job?.phases;
  if (!phases) return "";
  const lines = [];
  if (phases.lumi.stage) lines.push(lumiTrackName(phases.lumi) + ": " + phases.lumi.stage);
  const explanation = phases.explanation;
  if (EXPLANATION_ACTIVE.includes(explanation.state)) {
    const step = EXPLANATION_STAGE_LABELS[explanation.stage];
    lines.push("장면 설명: " + (step ? step + " 중" : "준비 중") + " · 건너뛴 뒤에는 위험 유형만 먼저 보여요");
  } else if (explanation.state === "completed") {
    lines.push("장면 설명: 건너뛴 뒤 장면 설명을 보여줄 수 있어요");
  } else {
    lines.push("장면 설명: 없음 · 건너뛴 뒤에는 위험 유형만 보여요" + (explanation.error ? " (" + explanation.error + ")" : ""));
  }
  return lines.join("\n");
}

// Keep refreshing while either track still moves: a playable job may still be preparing its explanation.
function jobIsActive(job) {
  return job.status === "queued" || job.status === "running" ||
    EXPLANATION_ACTIVE.includes(job.phases?.explanation?.state);
}
