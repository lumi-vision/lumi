"use strict";
// Engine hazard type -> the name the viewer sees (2026-12-08). The table is the root's config/hazard_display.json,
// sent by /api/config as hazard_display[model id]; without it every type keeps its own name. Saved results, the
// analysis request and the chatbot request keep engine types; only what is shown changes.

function hazardDisplayTable(config, model) {
  return config?.hazard_display?.[model?.id] || {};
}

// Shown names of some engine types, each once (정적·동적 공간 패턴 -> 공간 패턴, 교집합 -> its two types).
function displayHazardTypes(types, table) {
  const shown = [];
  for (const type of types || []) {
    for (const name of table?.[type]?.display || [type]) if (!shown.includes(name)) shown.push(name);
  }
  return shown;
}

// The name inside a sentence; a grouped type keeps what it was in brackets (공간 패턴(움직이는 무늬)).
function explainHazardType(type, table) {
  const rule = table?.[type];
  const base = displayHazardTypes([type], table).join(" + ");
  return rule?.detail ? base + "(" + rule.detail + ")" : base;
}

// One danger segment per shown type, so the skip button, the caption and the timeline list each shown type once.
function displayDangerSegments(segments, table) {
  if (!Array.isArray(segments)) return segments;
  return segments.flatMap(segment => typeof segment?.risk === "string" && segment.risk.trim()
    ? displayHazardTypes([segment.risk.trim()], table).map(risk => ({...segment, risk}))
    : [segment]);
}

// Skip button and caption on the corrected video (backlog 19): the corrected video keeps the original timeline, so it
// offers the original's danger ranges at the same times, plus any range still left in the corrected video.
function resultSkipSegments(result, table) {
  const lists = [result?.danger_segments, result?.processed_danger_segments].filter(Array.isArray);
  return lists.length ? lists.flatMap(list => displayDangerSegments(list, table)) : undefined;
}

// Analysis options: one checkbox per shown type. `types` are the engine types it selects, `own` the ones that
// decide whether it shows as checked (교집합 is selected by both 휘도 플래시 and 빠른 장면 전환).
function hazardOptionGroups(types, table) {
  return displayHazardTypes(types, table).map(label => {
    const covered = types.filter(type => displayHazardTypes([type], table).includes(label));
    const own = covered.filter(type => displayHazardTypes([type], table).length === 1);
    return {label, types: covered, own: own.length ? own : covered};
  });
}

if (typeof module !== "undefined") {
  module.exports = {hazardDisplayTable, displayHazardTypes, explainHazardType, displayDangerSegments, resultSkipSegments,
                    hazardOptionGroups};
}
