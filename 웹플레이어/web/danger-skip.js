"use strict";

function mergeDangerSegments(segments) {
  if (!Array.isArray(segments)) return [];
  const valid = segments.filter(segment =>
    segment && Number.isFinite(segment.start) && Number.isFinite(segment.end) &&
    segment.start >= 0 && segment.end > segment.start &&
    typeof segment.risk === "string" && segment.risk.trim()
  ).sort((a, b) => a.start - b.start);

  const merged = [];
  for (const {start, end, risk, scene, view} of valid) {
    const entry = {start, end, risk: risk.trim(), scene: typeof scene === "string" ? scene.trim() : "", view};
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

function createDangerSkip(video, compare, caption, button, {riskLabel, timeLabel, isCompare}) {
  const offerBefore = 3;
  let segments = [];
  let selected;
  let offered;
  let source;
  let scope;
  let captionTimer;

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
    caption.hidden = true;
    caption.textContent = "";
  }

  function riskText(range) {
    const risks = [...new Set(range.entries.map(entry => entry.risk))];
    return risks.slice(0, 3).join(" · ") + (risks.length > 3 ? " 외" : "");
  }

  function showCaption(range) {
    const scenes = [...new Set(range.entries.map(entry => entry.scene).filter(Boolean))];
    const scene = scenes.slice(0, 2).join(" / ") + (scenes.length > 2 ? " 외" : "");
    const risk = riskText(range) + " 위험으로 건너뜀";
    const notice = scene ? scene + "\n" + risk : risk;
    clearTimeout(captionTimer);
    caption.hidden = false;
    caption.textContent = notice;
    captionTimer = setTimeout(clearCaption, Math.min(8000, Math.max(3500, notice.length * 85)));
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
    const target = Math.min(range.end, video.duration);
    if (target <= range.start) return;
    selected = null;
    showCaption(range);
    if (target === video.duration) video.pause();
    video.currentTime = target;
    if (isCompare() && compare.readyState >= 1 && Number.isFinite(compare.duration)) {
      compare.currentTime = Math.min(target, compare.duration);
    }
    updateOffer();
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
    clearCaption();
    updateOffer();
  }

  function reset() {
    scope = undefined;
    source = undefined;
    segments = [];
    selected = null;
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
