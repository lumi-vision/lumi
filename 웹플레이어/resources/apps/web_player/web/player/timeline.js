import { chosenJob, chosenModel, chosenResult } from "../analysis/model.js";
import { selectRiskMarker } from "../chat/conversation.js";
import { api } from "../common/http.js";
import { state } from "../common/state.js";
import { $, compare, formatTime, video } from "../common/ui.js";

const dangerSkip = createDangerSkip(video, compare, $("skip-caption"), $("skip-action"), {
  riskLabel: $("skip-warning-risk"),
  timeLabel: $("skip-warning-time"),
  isCompare: () => state.view === "compare",
  describe: describeSkip,
  engineTitle: () => skipCaptionTitle(chosenModel()),
});
const riskTimeline = createRiskTimeline(
  video,
  $("seek-wrap"),
  $("seek"),
  $("risk-timeline"),
  $("risk-timeline-status"),
  $("risk-timeline-tooltip"),
  formatTime,
  (range, position) => {
    dangerSkip.selectRange(range);
    selectRiskMarker(range, position);
  },
);
function dangerInfoForView(result, view, model) {
  if (!result) return {};
  const table = hazardDisplayTable(state.config, model); // hazard-display.js
  const original = displayDangerSegments(result.danger_segments, table);
  const processed = displayDangerSegments(result.processed_danger_segments, table);
  const prefix = dangerViewPrefix(model);
  const originalLabel = prefix + "원본";
  const processedLabel = prefix ? prefix + "보정본" : "처리 결과";
  if (view === "result") {
    return {
      segments: processed,
      label: Array.isArray(processed) ? processedLabel : processedLabel + " 위험 구간 정보 없음",
    };
  }
  if (view === "compare") {
    const segments = [
      ...(original || []).map((segment) => ({ ...segment, risk: "원본 " + segment.risk, view: "original" })),
      ...(processed || []).map((segment) => ({ ...segment, risk: "보정본 " + segment.risk, view: "result" })),
    ];
    if (!Array.isArray(original) && !Array.isArray(processed))
      return { label: "비교 보기 위험 구간 정보 없음" };
    return { segments, label: Array.isArray(processed) ? "비교 보기" : "비교 보기 · 원본" };
  }
  return { segments: original, label: Array.isArray(original) ? originalLabel : "" };
}
// The explanation pipeline's saved caption of a range that was skipped (spec 04 §2.1). Any failure keeps the
// hazard types the caption already shows.
async function describeSkip(range) {
  const job = chosenJob();
  if (!job) return null;
  try {
    return await api("/api/jobs/" + encodeURIComponent(job.id) + "/skip-scene", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ view: state.view, start: range.start, end: range.end }),
    });
  } catch {
    return null;
  }
}
function renderSeekCurve() {
  const graph = $("seek-risk-curve");
  const result = chosenResult();
  // In compare view the main timeline belongs to the original video.
  const curve =
    state.view === "result"
      ? result?.processed_risk_curve || result?.verified_strengths?.[0]?.risk_curve
      : result?.risk_curve;
  const duration = video.duration;
  if (!curve?.length || !(duration > 0) || !Number.isFinite(duration)) {
    graph.setAttribute("hidden", "");
    return;
  }
  const modelId = chosenModel()?.id;
  const title = "종합 위험도 (0–100)";
  // B2 calibrates its score to 50 at the detection boundary. APPLE flags scores above 1.
  const thresholds = { "lumi-partial-b2": 50, "lumi-partial-1-1": 50, "lumi-stft-1-1": 50 };
  const threshold = thresholds[modelId];
  const scoreY = (score) => 39 - (38 * score) / 100;
  const guide = graph.querySelector(".curve-threshold");
  const caption = threshold == null ? "" : "임계값 " + threshold + "점";
  if (threshold != null) {
    guide.setAttribute("y1", scoreY(threshold));
    guide.setAttribute("y2", scoreY(threshold));
  }
  guide.setAttribute("visibility", caption ? "visible" : "hidden");
  const description = [title, caption].filter(Boolean).join(" · ");
  graph.querySelector("title").textContent = title;
  graph.setAttribute("aria-label", description);
  const coords = curve.map(([time, score]) => [
    Math.max(0, Math.min(1000, (1000 * time) / duration)).toFixed(2),
    scoreY(score).toFixed(2),
  ]);
  const line = "M" + coords.join(" L");
  graph.querySelector(".curve-line").setAttribute("d", line);
  graph.querySelector(".curve-fill").setAttribute("d", line + " V40 H" + coords[0][0] + " Z");
  graph.removeAttribute("hidden");
}
video.addEventListener("durationchange", renderSeekCurve);

function updateDangerControls(result, model) {
  const { segments, label } = dangerInfoForView(result, state.view, model);
  const scope = [chosenJob()?.id, state.view].join(":");
  // The corrected video skips the original's ranges too, at the same times (backlog 19, hazard-display.js).
  dangerSkip.setSegments(
    state.view === "result" ? resultSkipSegments(result, hazardDisplayTable(state.config, model)) : segments,
    scope,
  );
  riskTimeline.setSegments(segments, label);
  renderSeekCurve();
}

export { dangerSkip, riskTimeline, updateDangerControls };
