"""MCP adapter between web analysis jobs and the LUMI explanation pipeline (spec 03 §0, M3·M4).

This is the only place that turns web values (seconds, `model_id`, web job id) into pipeline values
(integer ms, `detections`, pipeline `job_id`, `segment_id`). The pipeline starts as soon as the LUMI original
check has written its measurement file, so it runs alongside the dimming candidates.

Isolation: nothing here changes a web job's status or its LUMI verdict. A finished pipeline only adds its
segment ids and saved subtitles to the original danger segments (M4). When the MCP server, the pipeline or any
AI step fails, correction, skip buttons and the timeline keep working; only `pipeline_status` says
`failed` and the captions keep showing the hazard types.
"""
import asyncio
from datetime import timedelta
import ipaddress
import json
import logging
import os
import re
from pathlib import Path
import time
from urllib.parse import urlsplit

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.exceptions import McpError
from mcp.types import CONNECTION_CLOSED
from pydantic import ValidationError

from apps.web_player.backend.contracts import (B2_ENGINE_NAMES, B2_HAZARD_TYPES, CORRECTION_CHECKED, PIPELINE_MODELS, Correction,
                              DangerSegment, SavedSubtitle)
from apps.web_player.backend.engine_link import lumi_engine  # noqa: F401  (loads the shared package)
from core.engine import result as engine_result

# core/engine/runner/b2_video.py writes the measurement file right after the original check (core.engine.result).
MEASUREMENTS_FILE, MEASUREMENTS_FORMAT = engine_result.MEASUREMENTS_FILE, engine_result.MEASUREMENTS_FORMAT
RESULT_FILE = "pipeline-result.json"
JUDGMENT_COLUMNS = engine_result.JUDGMENT_COLUMNS  # engine verdicts, not measurements
to_ms, ms_span, is_number_list = engine_result.to_ms, engine_result.ms_span, engine_result.is_number_list
ACTIVE = ("waiting", "queued", "running")
CLEARED = {"pipeline_status": None, "pipeline_job_id": None, "pipeline_stage": None,
           "pipeline_progress": None, "pipeline_error": None}
UNREACHABLE = "장면 설명 서버에 연결하지 못했어요."
NO_RESPONSE = "장면 설명 서버가 응답하지 않아요."
SKIP_LOOKUP_SECONDS = 5  # the player already shows the hazard types; a late caption is simply not shown
NOTICE_SECONDS = 3  # the notice must not hold up the page; the fallback below stands in for it
NOTICE_CACHE_SECONDS = 300  # the MCP server reads its settings at start, so the answer rarely changes
NOTICE_RETRY_SECONDS = 30  # after a failed lookup, keep the fallback for a short while
NOTICE_MAX_LENGTH = 600
NOTICE_FALLBACK = ("장면 설명 서버에서 설정을 확인하지 못했어요. 설정에 따라 장면 설명을 위해 영상의 일부 프레임이 "
                   "외부 AI 서비스(기본: OpenAI)로 전송될 수 있어요.")
logger = logging.getLogger("lumi.pipeline")


class PipelineError(RuntimeError):
    """A failure the user sees as "설명 준비 실패"; the web job is not affected."""


class NoResponse(PipelineError):
    """The MCP server did not answer a call in time (it may be off, busy or gone)."""


def unreachable(error):
    """True when the MCP server could not be reached or did not answer, not when it answered with an error.

    Only then may a skip caption fall back to the subtitle copy saved in the web result (M4).
    """
    return any(isinstance(item, (NoResponse, TimeoutError, ConnectionError, httpx.TransportError))
               or (isinstance(item, McpError) and item.error.code == CONNECTION_CLOSED)
               for item in leaves(error))


def pipeline_url():
    """`LUMI_PIPELINE_MCP_URL`, or None when the pipeline is not connected. Loopback only (spec 01 §3.1)."""
    value = os.getenv("LUMI_PIPELINE_MCP_URL", "").strip()
    if not value:
        return None
    parts = urlsplit(value)
    host = parts.hostname or ""
    try:
        loopback = host == "localhost" or ipaddress.ip_address(host).is_loopback
    except ValueError:
        loopback = False
    if parts.scheme != "http" or not loopback:
        raise ValueError("LUMI_PIPELINE_MCP_URL은 같은 PC의 MCP 서버 주소(http://127.0.0.1:포트/mcp)여야 해요.")
    return value


def detections_from_measurements(record, model_id):
    """Build the `detections` input (spec 02 §4) from the measurement file of one LUMI run (core.engine)."""
    try:
        return engine_result.detections_from_measurements(record, model_id)
    except engine_result.EngineResultError as exc:
        raise PipelineError(str(exc)) from exc


def engine_segment(record, model_id):
    """(segment_id, (start_ms, end_ms, hazard_type)) of a pipeline segment record, or None when the record is
    not one of this LUMI engine's segments: R2 and DL records never stand in for each other."""
    try:
        segment = record["segment"]
        span = segment["start_ms"], segment["end_ms"]
        # Match V3 explanations back to the unchanged DL timeline and skip buttons.
        risk = segment["hazard_type"]
        if (model_id == "lumi-partial-1-1" and risk == "정적 공간 패턴"
                and segment.get("source") == "vendor"
                and (segment.get("model_extra") or {}).get("pattern_model") == "regnet_y_1_6gf_b2_trunc"):
            risk = "공간 패턴"
        if (segment["model"]["name"] != B2_ENGINE_NAMES[model_id]
                or risk not in B2_HAZARD_TYPES[model_id]
                or not isinstance(segment["segment_id"], str) or any(type(value) is not int for value in span)):
            return None
        return segment["segment_id"], (*span, risk)
    except (KeyError, TypeError):
        return None


def saved_subtitle(record):
    """The pipeline's saved skip subtitle of a segment record, or None.

    Only `record.subtitle` counts. When the pipeline made none, or it does not fit the web contract, there is no
    caption: the evidence, such as the VLM scene text of a low-information segment, never stands in for it.
    """
    subtitle = record.get("subtitle")
    if not isinstance(subtitle, dict):
        return None
    try:
        return SavedSubtitle(scene=subtitle.get("scene_line"), reason=subtitle.get("reason_line"),
                             low_info=subtitle.get("low_info")).model_dump()
    except ValidationError:
        return None


def saved_copy(segment, result, model_id):
    """The subtitle copy `attach_pipeline` kept on a web danger segment, or None.

    Used only while the MCP server is off or silent. The same checks as a live record apply: the copy must come
    from this job's pipeline job and from this LUMI engine (name kept in the result), the hazard type must be one
    the engine checks, and the copy sits on the very segment whose span and type matched the pipeline record.
    """
    if (result.get("pipeline_engine") != B2_ENGINE_NAMES.get(model_id) or segment.segment_id is None
            or segment.risk not in B2_HAZARD_TYPES.get(model_id, ())):
        return None
    try:
        return SavedSubtitle(scene=segment.scene, reason=segment.reason, low_info=segment.low_info).model_dump()
    except ValidationError:  # no copy: the pipeline made no subtitle for this segment
        return None


def attach_pipeline(result, pipeline_result, model_id, pipeline_job_id):
    """Copy the pipeline's segment ids and saved subtitles into the web result's original danger segments.

    The result keeps the `pipeline_job_id` and engine name they came from, so a segment id is only ever looked up
    in that job and a copy is only ever shown for that engine.
    """
    if not isinstance(result.get("danger_segments"), list):
        return result
    records = {}
    for record in pipeline_result.get("segments") or []:
        found = engine_segment(record, model_id)
        if found is not None:
            records[found[1]] = found[0], record
    segments = []
    for value in result["danger_segments"]:
        try:
            segment = DangerSegment.model_validate(value)
        except ValidationError:
            segments.append(value)
            continue
        match = records.get((*ms_span(segment.start, segment.end), segment.risk))
        if match is None:
            segments.append(value)
            continue
        segment_id, record = match
        subtitle = saved_subtitle(record) or {"scene": "", "reason": "", "low_info": False}
        explained = {**value, **subtitle, "segment_id": segment_id}
        try:
            DangerSegment.model_validate(explained)
        except ValidationError:  # e.g. an id of another format: leave the LUMI segment as it was
            explained = value
        segments.append(explained)
    return {**result, "danger_segments": segments, "pipeline_job_id": pipeline_job_id,
            "pipeline_engine": B2_ENGINE_NAMES[model_id]}


def overlaps(segment, other):
    return segment.risk == other.risk and segment.start < other.end and other.start < segment.end


def correction_record(model_id, analysis_mode, job_status, result=None):
    """`correction` (spec 02 §5) of a LUMI analysis job in the given web job state, or None for other models.

    Only the web result is read; the engine is never run again. A segment is `verified` only when a candidate
    passed the same engine's re-check and the processed video has no danger segment of its type over its span.
    Segment ids come from the attached pipeline, so a result without them lists no segments.
    """
    if model_id not in PIPELINE_MODELS:
        return None
    result = result or {}
    if analysis_mode == "detect":
        status = "not_requested"
    elif job_status in ("failed", "cancelled"):
        status = job_status
    elif job_status != "completed":
        status = "running"
    else:
        status = "completed" if result.get("verified_strengths") else "no_verified_candidate"
    strengths, segments = [], []
    if status in CORRECTION_CHECKED:
        for choice in result.get("verified_strengths") or []:
            filename = choice.get("filename") or choice["url"].rsplit("/", 1)[-1]
            strengths.append({"reduction_percent": choice["reduction_percent"], "filename": filename,
                              "corrections": choice.get("corrections", [])})
        # A processed segment that is not readable could hide a detection: then no segment counts as verified.
        try:
            processed = [DangerSegment.model_validate(item) for item in result.get("processed_danger_segments") or []]
        except ValidationError:
            processed = None
        for value in result.get("danger_segments") or []:
            try:
                segment = DangerSegment.model_validate(value)
            except ValidationError:
                continue
            if segment.segment_id is not None:
                passed = (status == "completed" and processed is not None
                          and not any(overlaps(segment, other) for other in processed))
                segments.append({"segment_id": segment.segment_id, "status": "verified" if passed else "failed"})
    return Correction(status=status, engine={"model_id": model_id, "name": B2_ENGINE_NAMES[model_id]},
                      verified_strengths=strengths, segments=segments).model_dump()


def skip_caption(status, scene="", reason="", low_info=False):
    return {"status": status, "scene": scene, "reason": reason, "low_info": low_info}


SKIP_SCENE_LIMIT = 80


def _scene_terms(line):
    """Normalize only for comparison. Display an intact original sentence."""
    text = re.sub(r"(검은색|검정색?|검은)(과|와)?\s*(흰색|하얀색|흰)", "흑백", line)
    text = re.sub(r"춤을\s*추", "춤추", text.replace("패턴", "무늬"))
    text = re.sub(r"춤을\s*춤\b|춤춘다\b", "춤추는", text)
    terms, actions = set(), set()
    for word in re.findall(r"\w+", text.casefold()):
        verb = re.fullmatch(r"(.+?)(?:한다|하는|하고|하며|함|되어|된다|되는|되고|되며|됨|는다|는|며|고|다|짐)", word)
        if verb and len(verb[1]) >= 2:
            actions.add(verb[1])
            terms.add(verb[1])
            continue
        term = re.sub(r"(?<=.)(?:에서|으로|에게|에는|은|는|이|가|을|를|에|의|과|와|도)$", "", word)
        if term not in {"여러", "있", "가운데", "위", "대조", "장면", "강한", "강렬한"}:
            terms.add(term)
    return terms, actions


def _same_scene(first, second):
    if first == second:
        return True
    left, a = _scene_terms(first)
    right, b = _scene_terms(second)
    if left and left == right and a == b:
        return True
    # Do not merge on shared scenery alone, or when directions or negation change.
    if not (a & b) or any(re.match(r"^(?:안$|못$|왼쪽|오른쪽|위로|아래로|않|없|멈)", t) for t in left ^ right):
        return False
    shared = len(left & right)
    return shared >= 4 and shared >= 0.8 * min(len(left), len(right))


def skip_reason(risks, reasons):
    if set(risks) == {"정적 공간 패턴", "동적 공간 패턴"}:
        return "화면에 반복 무늬가 넓게 나타나고 움직이기도 해서 건너뛰었어요."
    unique = list(dict.fromkeys(reasons))
    return " ".join(unique) if len(unique) <= 2 else ""


def skip_scene(lines):
    """Keep complete descriptions in playback order, including for older saved jobs."""
    selected = []
    for line in dict.fromkeys(text.strip() for text in lines):
        if not line:
            continue
        if len(line) > SKIP_SCENE_LIMIT:
            ends = re.finditer(r"""[.!?。！？]+["'”’」』)]*(?=\s|$)""", line)
            stop = max((m.end() for m in ends if m.end() <= SKIP_SCENE_LIMIT), default=0)
            line = line[:stop]
        if not line or any(_same_scene(previous, line) for previous in selected):
            continue
        if len(" / ".join([*selected, line])) > SKIP_SCENE_LIMIT:
            continue
        selected.append(line)
        if len(selected) == 2:
            break
    return " / ".join(selected)


def leaves(error):
    if isinstance(error, BaseExceptionGroup):
        for item in error.exceptions:
            yield from leaves(item)
    else:
        yield error


def tool_error(result):
    text = " ".join(getattr(item, "text", "") for item in result.content).strip()
    if text.startswith("Error executing tool") and ": " in text:
        text = text.split(": ", 1)[1]
    return text[:300] or "장면 설명 서버가 요청을 처리하지 못했어요."


class McpPipeline:
    """Call the LUMI MCP server over Streamable HTTP, one short session per call."""

    def __init__(self, url):
        self.url = url

    async def call(self, name, arguments, timeout=30.0):
        try:
            async with asyncio.timeout(timeout + 10):
                async with (httpx.AsyncClient(timeout=httpx.Timeout(10, read=timeout), follow_redirects=False) as http,
                            streamable_http_client(self.url, http_client=http) as (read, write, _),
                            ClientSession(read, write) as session):
                    await session.initialize()
                    result = await session.call_tool(name, arguments, read_timeout_seconds=timedelta(seconds=timeout))
        except Exception as exc:
            # Only this call's own limits land here (the follower's overall limit arrives as cancellation);
            # the MCP client reports them wrapped in task-group exception groups.
            if any(isinstance(item, TimeoutError)
                   or (isinstance(item, McpError) and item.error.code == httpx.codes.REQUEST_TIMEOUT)
                   for item in leaves(exc)):
                raise NoResponse(NO_RESPONSE) from exc
            raise
        if result.isError:
            raise PipelineError(tool_error(result))
        if not isinstance(result.structuredContent, dict):
            raise PipelineError("장면 설명 서버의 응답 형식이 올바르지 않아요.")
        return result.structuredContent


class PipelineLink:
    """Start, follow, cancel and resume the pipeline jobs of web analysis jobs."""

    def __init__(self, store, client=None):
        self.store = store
        self.config_error = None
        try:
            url = pipeline_url()
        except ValueError as exc:
            url, self.config_error = None, str(exc)
        self.client = client if client is not None else (McpPipeline(url) if url else None)
        self.poll_seconds = float(os.getenv("LUMI_PIPELINE_POLL_SECONDS", "1"))
        self.timeout = float(os.getenv("LUMI_PIPELINE_TIMEOUT", "1800"))
        self.tasks = {}
        self.keep_remote = set()
        self._notice = (None, 0.0)  # (text, monotonic time it expires)

    @property
    def enabled(self):
        return self.client is not None or self.config_error is not None

    def applies(self, job):
        return self.enabled and job.get("kind") == "analysis" and job.get("model_id") in PIPELINE_MODELS

    def patch(self, job_id, **values):
        return self.store.patch("jobs", job_id, preserve_order=True, **values)

    async def explanation_notice(self):
        """The privacy notice of the explanation pipeline (spec 06 §2.4), or None.

        The root MCP server words it from its own settings (`get_pipeline_capabilities`): which service gets the
        keyframes and the chat evidence. None when the pipeline is not connected (no frame leaves this PC) or
        the server uses no external service. When the server cannot be asked, the fallback says that frames may
        be sent, since the default backend is OpenAI.
        """
        if self.client is None:
            return None
        text, expires = self._notice
        if time.monotonic() < expires:
            return text
        try:
            async with asyncio.timeout(NOTICE_SECONDS):
                reply = await self.client.call("get_pipeline_capabilities", {}, timeout=NOTICE_SECONDS)
            notice = reply.get("privacy_notice")
            if notice is not None and (not isinstance(notice, str) or not notice.strip()):
                raise PipelineError("장면 설명 서버의 안내 문구 형식이 올바르지 않아요.")
            text, keep = (notice.strip()[:NOTICE_MAX_LENGTH] if notice else None), NOTICE_CACHE_SECONDS
        except Exception as exc:  # the notice must never break the page
            logger.info("Pipeline privacy notice unavailable (%s)", type(exc).__name__)
            text, keep = NOTICE_FALLBACK, NOTICE_RETRY_SECONDS
        self._notice = (text, time.monotonic() + keep)
        return text

    def begin(self, job, analysis, out, source):
        """Call when the local LUMI run starts; the pipeline starts once the original check is saved."""
        if not self.applies(job):
            return
        self.patch(job["id"], **{**CLEARED, "pipeline_status": "waiting"})
        self._spawn(job["id"], self._track(job["id"], out, start=lambda: self._start(job, analysis, out, source)))

    def resume(self, job, out):
        """After a web server restart, keep following a pipeline that was still running."""
        self._spawn(job["id"], self._track(job["id"], out, pipeline_job_id=job["pipeline_job_id"]))

    def _spawn(self, job_id, coroutine):
        task = asyncio.create_task(coroutine)
        self.tasks[job_id] = task
        task.add_done_callback(lambda done: self.tasks.pop(job_id, None) if self.tasks.get(job_id) is done else None)

    async def stop(self, job_id, *, cancel_remote=True):
        task = self.tasks.get(job_id)
        if task is None or task.done():
            return
        if not cancel_remote:
            self.keep_remote.add(job_id)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        self.keep_remote.discard(job_id)

    async def close(self):
        """Stop following without cancelling the pipeline jobs; a restart resumes them."""
        await asyncio.gather(*(self.stop(job_id, cancel_remote=False) for job_id in list(self.tasks)))

    async def _start(self, job, analysis, out, source):
        if self.client is None:
            raise PipelineError(self.config_error)
        path = out / MEASUREMENTS_FILE
        while not path.is_file():
            if analysis.done():
                if path.is_file():
                    break
                if analysis.cancelled() or analysis.exception() is not None:
                    raise asyncio.CancelledError  # the web job failed; its handler stops this follower
                raise PipelineError("루미 측정 파일이 없어 장면 설명을 시작하지 않았어요.")
            await asyncio.wait({analysis}, timeout=0.25)
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise PipelineError("루미 측정 파일을 읽지 못해 장면 설명을 시작하지 않았어요.") from exc
        detections = detections_from_measurements(record, job["model_id"])
        # A new web analysis is a new request: an earlier failed or cancelled run of the same input restarts.
        started = await self.client.call("start_pipeline_analysis", {
            "video_path": str(source), "retry_failed": True, "detections": detections,
        })
        values = {"pipeline_job_id": started["job_id"]}
        if started["status"] in ("queued", "running"):  # "completed" is set only once the result is saved
            values["pipeline_status"] = started["status"]
        self.patch(job["id"], **values)
        return started["job_id"]

    async def _track(self, job_id, out, *, start=None, pipeline_job_id=None):
        try:
            if pipeline_job_id is None:
                pipeline_job_id = await start()
            async with asyncio.timeout(self.timeout):
                await self._follow(job_id, pipeline_job_id, out)
        except asyncio.CancelledError:
            if job_id not in self.keep_remote:
                self.patch(job_id, pipeline_status="cancelled", pipeline_error=None)
                await self._cancel_remote(job_id, pipeline_job_id)
            raise
        except TimeoutError:
            self.patch(job_id, pipeline_status="failed", pipeline_error="장면 설명 준비 시간이 초과됐어요.")
            await self._cancel_remote(job_id, pipeline_job_id)
        except PipelineError as exc:
            self.patch(job_id, pipeline_status="failed", pipeline_error=str(exc))
        except Exception as exc:  # transport errors, server crashes: never reach the web job
            logger.warning("Pipeline link for job %s failed (%s)", job_id, type(exc).__name__)
            self.patch(job_id, pipeline_status="failed", pipeline_error=UNREACHABLE)

    async def _follow(self, job_id, pipeline_job_id, out):
        last = None
        while True:
            status = await self.client.call("get_pipeline_status", {"job_id": pipeline_job_id})
            state = status.get("status")
            if state == "completed":
                result = await self.client.call("get_pipeline_result", {"job_id": pipeline_job_id, "format": "json"},
                                                timeout=120)
                self._save(job_id, out, result, status, pipeline_job_id)
                return
            if state in ("failed", "cancelled"):
                self.patch(job_id, pipeline_status=state, pipeline_stage=status.get("stage"),
                           pipeline_error=status.get("error_message") or None)
                return
            if state not in ("queued", "running"):
                raise PipelineError("장면 설명 서버가 알 수 없는 상태를 보냈어요.")
            current = (state, status.get("stage"), status.get("progress"))
            if current != last:
                self.patch(job_id, pipeline_status=state, pipeline_stage=current[1], pipeline_progress=current[2])
                last = current
            await asyncio.sleep(self.poll_seconds)

    def _save(self, job_id, out, result, status, pipeline_job_id):
        if not isinstance(result.get("segments"), list):
            raise PipelineError("장면 설명 결과 형식이 올바르지 않아요.")
        job = self.store.get("jobs", job_id)
        if not out.is_dir() or job is None:
            return  # the web job was deleted meanwhile; never recreate its folder
        if job.get("pipeline_job_id") != pipeline_job_id:
            raise PipelineError("장면 설명 결과가 이 분석의 작업이 아니에요.")
        temporary = out / (RESULT_FILE + ".tmp")
        temporary.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        temporary.replace(out / RESULT_FILE)
        values = {"pipeline_status": "completed", "pipeline_stage": status.get("stage"), "pipeline_progress": 100,
                  "pipeline_error": None}
        if job["status"] == "completed" and isinstance(job.get("result"), dict):
            # The analysis finished first; otherwise `explain_result` attaches it when the analysis finishes.
            values["result"] = attach_pipeline(job["result"], result, job["model_id"], pipeline_job_id)
            # The correction record names segments by pipeline id: fill them in now (spec 02 §5).
            values["correction"] = correction_record(job["model_id"], job.get("analysis_mode", "verify"),
                                                     "completed", values["result"])
        self.patch(job_id, **values)

    def explain_result(self, job_id, result, out):
        """Call right before saving a finished analysis: attach a pipeline result that finished earlier."""
        job = self.store.get("jobs", job_id)
        if job is None or job.get("pipeline_status") != "completed" or not job.get("pipeline_job_id"):
            return result
        try:
            saved = json.loads((out / RESULT_FILE).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            logger.warning("Saved pipeline result of job %s is unreadable", job_id)
            return result
        return attach_pipeline(result, saved, job["model_id"], job["pipeline_job_id"])

    async def describe_skip(self, job, original, segments):
        """The saved pipeline subtitle of a skipped range (spec 04 §2.1, W03). Never describes frames itself.

        `segments` are the web danger segments of the range. The MCP server's record comes first, since the
        reinforcement agent may have rewritten it after the analysis finished. Only when the server is off or does
        not answer, the copy saved in the analysis result (`saved_copy`) stands in for it.

        Any doubt gives the hazard types only (`unavailable`): not a LUMI pipeline job, pipeline failed or
        cancelled, a record of another job or engine, the server answered with an error, or no saved subtitle
        (neither live nor copy). A pipeline still running gives `preparing`.
        """
        status = job.get("pipeline_status")
        if not original or status is None:
            return skip_caption("unavailable")
        if status in ACTIVE:
            return skip_caption("preparing")
        pipeline_job_id = job.get("pipeline_job_id")
        result = job.get("result") or {}
        if (status != "completed" or self.client is None or not pipeline_job_id
                or result.get("pipeline_job_id") != pipeline_job_id
                or not segments or any(segment.segment_id is None for segment in segments)):
            return skip_caption("unavailable")
        try:
            async with asyncio.timeout(SKIP_LOOKUP_SECONDS):
                replies = await asyncio.gather(*(
                    self.client.call("get_segment_evidence",
                                     {"job_id": pipeline_job_id, "segment_id": segment.segment_id},
                                     timeout=SKIP_LOOKUP_SECONDS)
                    for segment in segments), return_exceptions=True)
        except TimeoutError:
            replies = [NoResponse(NO_RESPONSE)] * len(segments)
        explained = []
        for segment, reply in zip(segments, replies):
            if isinstance(reply, BaseException):
                if not unreachable(reply):  # the server answered: its "no" is not overruled by an old copy
                    logger.info("Skip caption of job %s unavailable (%s)", job["id"], type(reply).__name__)
                    return skip_caption("unavailable")
                saved = saved_copy(segment, result, job["model_id"])
                logger.info("Skip caption of job %s from the saved copy (%s): %s", job["id"],
                            type(reply).__name__, "found" if saved else "none")
            else:
                expected = (segment.segment_id, (*ms_span(segment.start, segment.end), segment.risk))
                if not isinstance(reply, dict) or engine_segment(reply, job["model_id"]) != expected:
                    return skip_caption("unavailable")
                saved = saved_subtitle(reply)
            if saved is None:
                return skip_caption("unavailable")
            explained.append(saved)
        # Describe the scene from a segment with enough information; only when every segment lacks it, show the
        # pipeline's low-information line (spec 04, 08 §1).
        informed = [item for item in explained if not item["low_info"]]
        scene = skip_scene(item["scene"] for item in (informed or explained[:1]))
        if not scene:
            return skip_caption("unavailable")
        reason = skip_reason((segment.risk for segment in segments), (item["reason"] for item in explained))
        return skip_caption("ready", scene, reason, not informed)

    def shared(self, job_id, pipeline_job_id):
        """Pipeline jobs are cached by content, so two web jobs can follow the same one."""
        return any(other["id"] != job_id and other.get("pipeline_job_id") == pipeline_job_id
                   and other.get("pipeline_status") in ("queued", "running") for other in self.store.all("jobs"))

    async def _cancel_remote(self, job_id, pipeline_job_id):
        if pipeline_job_id is None or self.client is None or self.shared(job_id, pipeline_job_id):
            return
        try:
            await self.client.call("cancel_pipeline_analysis", {"job_id": pipeline_job_id}, timeout=5)
        except Exception as exc:
            logger.info("Could not cancel pipeline job for %s (%s)", job_id, type(exc).__name__)

    def recover(self, results):
        """On startup: resume pipelines of finished web jobs, close those of interrupted ones."""
        for job in self.store.all("jobs"):
            if job.get("pipeline_status") not in ACTIVE:
                continue
            if job["status"] == "completed" and job.get("pipeline_job_id") and self.client is not None:
                self.resume(job, Path(results) / job["id"])
            else:
                self.patch(job["id"], pipeline_status="cancelled", pipeline_error=None)
