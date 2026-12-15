"use strict";

function mergeDangerSegments(segments) {
  if (!Array.isArray(segments)) return [];
  const valid = segments.filter(segment =>
    segment && Number.isFinite(segment.start) && Number.isFinite(segment.end) &&
    segment.start >= 0 && segment.end > segment.start &&
    typeof segment.risk === "string" && segment.risk.trim()
  ).sort((a, b) => a.start - b.start);

  const merged = [];
  for (const {start, end, risk, view} of valid) {
    const entry = {start, end, risk: risk.trim(), view};
    const previous = merged.at(-1);
    if (previous && start <= previous.end) {
      previous.end = Math.max(previous.end, end);
      previous.entries.push(entry);
    } else {
      merged.push({start, end, entries: [entry]});
    }
  }
  return merged;
}

// describe(range) resolves to the saved explanation of a skipped range ({status, scene, reason}) or null.
// engineTitle() names the engine of the playing result for the caption tooltip (spec 04 §2.3).
function createDangerSkip(video, compare, caption, button, {riskLabel, timeLabel, isCompare, describe, engineTitle}) {
  const offerBefore = 3;
  const seekTolerance = 0.25;
  let segments = [];
  let selected;
  let offered;
  let source;
  let scope;
  let captionTimer;
  let captionToken = 0;
  let pendingSkip;

  function nextSegment(time) {
    let low = 0;
    let high = segments.length;
    while (low < high) {
      const middle = Math.floor((low + high) / 2);
      if (segments[middle].end <= time) low = middle + 1;
      else high = middle;
    }
    return segments[low];
  }

  function clearCaption() {
    clearTimeout(captionTimer);
    captionToken++;
    caption.hidden = true;
    caption.textContent = "";
    caption.title = "";
  }

  function riskText(range) {
    const risks = [...new Set(range.entries.map(entry => entry.risk))];
    return risks.slice(0, 3).join(" · ") + (risks.length > 3 ? " 외" : "");
  }

  function showText(notice, title) {
    clearTimeout(captionTimer);
    caption.hidden = false;
    caption.textContent = notice;
    caption.title = title;
    captionTimer = setTimeout(clearCaption, Math.min(8000, Math.max(3500, notice.length * 85)));
  }

  // Spec 04 §2.1: scene_line, then reason_line. Without a saved explanation only the hazard types are shown,
  // and a pipeline that is still running says so. Nothing here describes the scene itself.
  function skipCaption(range, description) {
    const skipped = riskText(range) + " 위험으로 건너뜀";
    if (description?.status === "preparing") return "설명을 준비하고 있어요\n" + skipped;
    const scene = description?.status === "ready" && typeof description.scene === "string"
      ? description.scene.trim() : "";
    const reason = scene && typeof description.reason === "string" ? description.reason.trim() : "";
    return scene ? scene + "\n" + (reason || skipped) : skipped;
  }

  // Called only once the video has reached the end of the range, so "건너뜀" is never shown for a skip that
  // did not happen. The hazard types show at once; a saved explanation replaces them when it arrives.
  // The engine is read at the skip: a late explanation belongs to the result that was playing then.
  function showSkipped(range) {
    const token = ++captionToken;
    const title = engineTitle?.() || "";
    showText(skipCaption(range), title);
    if (!describe) return;
    Promise.resolve().then(() => describe(range)).then(description => {
      if (token === captionToken && description) showText(skipCaption(range, description), title);
    }, () => {});
  }

  function updateOffer() {
    const time = video.currentTime;
    const duration = video.duration;
    const inWarningWindow = range => range && range.start < duration && range.end > time &&
      range.start <= time + offerBefore;
    const next = nextSegment(time);
    offered = Number.isFinite(duration)
      ? (inWarningWindow(selected) ? selected : inWarningWindow(next) ? next : null)
      : null;
    button.hidden = !offered;
    if (!offered) return;
    const risk = riskText(offered);
    const seconds = Math.ceil(offered.start - time);
    const timing = seconds > 0 ? seconds + "초 뒤" : "위험 구간 재생 중";
    if (riskLabel.textContent !== risk) riskLabel.textContent = risk;
    if (timeLabel.textContent !== timing) timeLabel.textContent = timing;
  }

  function selectRange(range) {
    selected = range;
    updateOffer();
  }

  button.addEventListener("click", () => {
    if (!offered || button.hidden) return;
    const range = offered;
    // Media times can round down to the preceding microsecond. Land just
    // beyond the half-open interval rather than offering the same skip again.
    const target = Math.min(range.end + 0.001, video.duration);
    if (target <= range.start) return;
    selected = null;
    clearCaption();
    pendingSkip = {range, target};
    if (target === video.duration) video.pause();
    video.currentTime = target;
    if (isCompare() && compare.readyState >= 1 && Number.isFinite(compare.duration)) {
      compare.currentTime = Math.min(target, compare.duration);
    }
    updateOffer();
  });

  video.addEventListener("seeked", () => {
    const skip = pendingSkip;
    pendingSkip = null;
    if (skip && Math.abs(video.currentTime - skip.target) <= seekTolerance) showSkipped(skip.range);
  });
  video.addEventListener("emptied", () => {
    pendingSkip = null;
  });
  for (const event of ["timeupdate", "durationchange", "seeked", "emptied", "ended"]) {
    video.addEventListener(event, updateOffer);
  }
  video.addEventListener("seeking", () => {
    selected = null;
    updateOffer();
  });

  function setSegments(value, context) {
    if (scope === context && (value === source || JSON.stringify(value) === JSON.stringify(source))) return;
    scope = context;
    source = value;
    segments = mergeDangerSegments(value);
    selected = null;
    pendingSkip = null;
    clearCaption();
    updateOffer();
  }

  function reset() {
    scope = undefined;
    source = undefined;
    segments = [];
    selected = null;
    pendingSkip = null;
    clearCaption();
    updateOffer();
  }

  return {setSegments, reset, selectRange};
}

function createRiskTimeline(video, wrap, seek, track, status, tooltip, formatTime, onSelect) {
  let source;
  let merged = [];
  let label = "";

  function showStatus(text, detected) {
    if (status.textContent !== text) status.textContent = text;
    status.classList.toggle("has-detections", detected);
    status.hidden = !text;
  }

  function render() {
    tooltip.hidden = true;
    const duration = video.duration;
    const ranges = Number.isFinite(duration) && duration > 0
      ? merged.filter(range => range.start < duration)
      : [];
    track.replaceChildren();
    for (const range of ranges) {
      const end = Math.min(range.end, duration);
      const risks = [...new Set(range.entries.map(entry => entry.risk))];
      const mark = document.createElement("button");
      mark.type = "button";
      mark.className = "risk-timeline-mark";
      mark.setAttribute("aria-label", preciseTime(range.start) + "–" + preciseTime(end) +
        " " + risks.slice(0, 3).join(" · ") + " 구간 선택");
      mark.style.left = range.start / duration * 100 + "%";
      mark.style.width = (end - range.start) / duration * 100 + "%";
      mark.addEventListener("click", event => {
        tooltip.hidden = true;
        const bounds = mark.getBoundingClientRect();
        const fraction = event.detail && bounds.width
          ? Math.min(0.999999, Math.max(0, (event.clientX - bounds.left) / bounds.width))
          : 0;
        onSelect(range, range.start + (end - range.start) * fraction);
      });
      track.append(mark);
    }
    track.hidden = ranges.length === 0;
    showStatus(
      !Array.isArray(source) ? label :
      merged.length === 0 ? label + " 검출 구간 없음" :
      ranges.length ? label + " 위험 구간 " + ranges.length + "개" : "",
      ranges.length > 0,
    );
  }

  function setSegments(value, viewLabel = "") {
    if (viewLabel === label && (value === source || JSON.stringify(value) === JSON.stringify(source))) return;
    source = value;
    label = viewLabel;
    merged = mergeDangerSegments(value);
    render();
  }

  function matchingSegments(time) {
    if (track.hidden) return [];
    return source.filter(segment => segment && segment.start <= time && time < segment.end &&
      typeof segment.risk === "string" && segment.risk.trim());
  }

  function preciseTime(time) {
    const hundredths = Math.round(time * 100);
    return formatTime(hundredths / 100) + "." + String(hundredths % 100).padStart(2, "0");
  }

  function showTooltipAt(time, position, width) {
    const lines = [...new Set(matchingSegments(time).map(({start, end, risk}) =>
      preciseTime(start) + "–" + preciseTime(Math.min(end, video.duration)) + " · " + risk.trim()))];
    tooltip.hidden = lines.length === 0;
    if (!lines.length) return;
    tooltip.textContent = lines.slice(0, 3).join("\n") + (lines.length > 3 ? "\n외 " + (lines.length - 3) + "개" : "");
    const half = tooltip.offsetWidth / 2;
    tooltip.style.left = Math.max(half, Math.min(position, width - half)) + "px";
  }

  wrap.addEventListener("pointermove", event => {
    if (track.hidden) return;
    const box = track.getBoundingClientRect();
    if (!box.width) return;
    const position = event.clientX - box.left;
    const time = Math.max(0, Math.min(1, position / box.width)) * video.duration;
    showTooltipAt(time, position + (box.left - wrap.getBoundingClientRect().left), wrap.clientWidth);
  });
  wrap.addEventListener("pointerleave", () => { tooltip.hidden = true; });
  function describePosition(time) {
    const risks = [...new Set(matchingSegments(time).map(segment => segment.risk.trim()))].join(" · ");
    seek.setAttribute("aria-valuetext", preciseTime(time) + (risks ? " · " + label + " " + risks : ""));
  }

  seek.addEventListener("input", () => {
    if (Number.isFinite(video.duration)) describePosition(Number(seek.value) / Number(seek.max) * video.duration);
  });
  video.addEventListener("seeked", () => {
    if (document.activeElement === seek) describePosition(video.currentTime);
  });
  seek.addEventListener("blur", () => seek.removeAttribute("aria-valuetext"));
  for (const event of ["durationchange", "emptied"]) video.addEventListener(event, render);

  return {setSegments};
}
