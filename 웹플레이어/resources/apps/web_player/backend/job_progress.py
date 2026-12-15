"""The two progress tracks of a LUMI analysis job, as the job API reports them (M6, spec 04 §2.2, W04).

The LUMI run (the original check, then in verify mode the dimming candidates and their re-check) and the scene
explanation (the pipeline over MCP) run side by side, so they are reported separately and never wait for each
other. A job is playable as soon as the LUMI run has finished, whatever the explanation is doing; a failed or
unreachable explanation only shows as `failed`/`off` and never touches the LUMI track.

Nothing here is stored: `job_phases` is computed from the job record for every API response. The values are
codes and numbers; the player turns them into text (`web/job-progress.js`).
"""
from apps.web_player.backend.contracts import PIPELINE_MODELS
from apps.web_player.backend.pipeline_adapter import ACTIVE

JOB_STATES = ("queued", "running", "completed", "failed", "cancelled")
# `get_pipeline_status` stages of the explanation pipeline (core/explanation/orchestrator.py), in run order.
EXPLANATION_STAGES = ("queued", "probe", "detecting", "scenes", "evidence", "agent", "warning", "completed")


def percent(value):
    """A whole percentage 0–100, or None when the value is missing or not an integer."""
    return max(0, min(100, value)) if type(value) is int else None


def lumi_phase(job):
    """The LUMI run. `mode: verify` is the correction (original check included), `detect` the original check only."""
    state = job.get("status") if job.get("status") in JOB_STATES else "queued"
    stage = job.get("stage") if isinstance(job.get("stage"), str) else None
    value = 100 if state == "completed" else percent(job.get("progress")) if state in ("queued", "running") else None
    return {"mode": job.get("analysis_mode", "verify"), "state": state, "percent": value, "stage": stage}


def explanation_phase(job, expected):
    """The scene explanation. `off`: not started for this job (pipeline not connected, not a local LUMI run, or a
    record from before M3). `expected` says a queued job will start it."""
    status = job.get("pipeline_status")
    if status is None:
        state = "waiting" if expected and job.get("status") == "queued" else "off"
        return {"state": state, "percent": None, "stage": None, "error": None}
    if status in ACTIVE:
        stage = job.get("pipeline_stage")
        return {"state": status, "percent": percent(job.get("pipeline_progress")),
                "stage": stage if stage in EXPLANATION_STAGES else None, "error": None}
    if status == "completed":
        return {"state": "completed", "percent": 100, "stage": None, "error": None}
    state = status if status in ("failed", "cancelled") else "failed"
    error = job.get("pipeline_error") if state == "failed" and isinstance(job.get("pipeline_error"), str) else None
    return {"state": state, "percent": None, "stage": None, "error": error}


def playable(job):
    """The LUMI run has finished with a result: the original (with skip buttons) or the processed video plays."""
    return job.get("status") == "completed" and isinstance(job.get("result"), dict)


def job_phases(job, explanation_expected=False):
    """`phases` of a LUMI R1/R2/DL analysis job, or None for subtitles and experimental models (V05)."""
    if job.get("kind") != "analysis" or job.get("model_id") not in PIPELINE_MODELS:
        return None
    return {"playable": playable(job), "lumi": lumi_phase(job),
            "explanation": explanation_phase(job, explanation_expected)}
