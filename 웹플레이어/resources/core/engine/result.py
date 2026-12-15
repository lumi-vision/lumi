"""루미 실행 결과 `EngineResult`와 02 §4 `detections` 변환(명세 12 §2.1).

`EngineResult`에서 웹의 `Prediction`(payload)과 설명 파이프라인의 `detections`를 모두 만든다.
"""
from dataclasses import dataclass, field
import json
from pathlib import Path

from .catalog import ModelInfo

MEASUREMENTS_FILE = "lumi-measurements.json"  # runner/b2_video.py가 원본 검사 직후 쓴다
MEASUREMENTS_FORMAT = "lumi-measurements/1"
JUDGMENT_COLUMNS = ("hazard_labels", "is_dangerous", "pattern_is_dynamic")  # 엔진 판정이지 측정값이 아니다


class EngineResultError(ValueError):
    """루미 결과나 측정 파일이 계약과 다르다."""


def to_ms(seconds):
    """초 → 정수 ms (02 §4: round(초 × 1000))."""
    return round(seconds * 1000)


def ms_span(start, end):
    """초 구간 → [start_ms, end_ms). 반올림으로 비지 않게 최소 1 ms (W06)."""
    start_ms = to_ms(start)
    return start_ms, max(to_ms(end), start_ms + 1)


def is_number_list(values):
    return isinstance(values, list) and all(
        value is None or (isinstance(value, (int, float)) and not isinstance(value, bool)) for value in values
    )


def detections_from_measurements(record, model_id):
    """루미 한 번 실행의 측정 파일 → 설명 파이프라인 입력 `detections`(02 §4)."""
    if not isinstance(record, dict) or record.get("format") != MEASUREMENTS_FORMAT:
        raise EngineResultError("루미 측정 파일 형식을 알 수 없어 장면 설명을 시작하지 않았어요.")
    if record.get("status") != "completed":
        raise EngineResultError("루미 측정을 저장하지 못해 장면 설명을 시작하지 않았어요.")
    try:
        engine = record["engine"]
        if engine["model_id"] != model_id:
            raise EngineResultError("측정 파일의 루미 버전이 분석 작업과 달라 장면 설명을 시작하지 않았어요.")
        segments = []
        for item in record["segments"]:
            start_ms, end_ms = ms_span(item["start"], item["end"])
            segment = {"start_ms": start_ms, "end_ms": end_ms, "hazard_type": item["hazard_type"]}
            if item.get("peak_risk"):
                segment["peak_risk"] = item["peak_risk"]
            segments.append(segment)
        # 프레임별 판정 라벨·플래그는 측정값이 아니다. 검사하지 않은 유형의 플래그는 모두 null이라 숫자 목록처럼
        # 보이므로 판정 열은 이름으로도 뺀다.
        measurements = {name: values for name, values in record["measurements"].items()
                        if name not in JUDGMENT_COLUMNS and is_number_list(values)}
        if "pattern_score" in measurements and "공간 패턴" in engine.get("hazard_types_supported", ()):
            # The frame classifier supplies no geometry. Historical consumers expect parallel null series.
            for name in ("pattern_area", "pattern_pairs", "pattern_cpd"):
                measurements.setdefault(name, [None] * len(measurements["frame_ms"]))
        return {"engine": engine, "hazard_types_checked": list(record["hazard_types_checked"]),
                "segments": segments, "measurements": measurements, "criteria": record["criteria"]}
    except (KeyError, TypeError, AttributeError) as exc:
        raise EngineResultError("루미 측정 파일 형식이 올바르지 않아 장면 설명을 시작하지 않았어요.") from exc


def read_measurements(folder: Path):
    """결과 폴더의 측정 기록. 없거나 읽을 수 없으면 None."""
    try:
        record = json.loads((Path(folder) / MEASUREMENTS_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return record if isinstance(record, dict) else None


@dataclass(frozen=True)
class EngineResult:
    """루미 한 번 실행의 결과.

    payload: 실행기(runner/b2_video.py) 출력 그대로. 구간은 초 단위 `danger_segments`, 보정 모드면
      `verified_strengths`(보정본 경로)와 `output_path`가 있다. 웹은 이것으로 `Prediction`을 만든다.
    measurements: 측정 기록(프레임 측정, 기준값 `criteria`, 마스크 요약, 엔진 버전·시청 조건).
    """
    model: ModelInfo
    analysis_mode: str
    hazard_types: list | None
    payload: dict
    output_dir: Path
    measurements: dict | None = None
    cached: bool = field(default=False, compare=False)  # 엔진 결과 캐시에서 꺼냈는가(P2)

    @property
    def model_id(self):
        return self.model.model_id

    @property
    def danger_segments(self):
        return list(self.payload.get("danger_segments") or [])

    @property
    def verified_strengths(self):
        return list(self.payload.get("verified_strengths") or [])

    @property
    def engine(self):
        """엔진 버전·시청 조건(측정 기록의 engine). 측정이 없으면 모델 이름만."""
        if self.measurements and isinstance(self.measurements.get("engine"), dict):
            return dict(self.measurements["engine"])
        return {"model_id": self.model.model_id, "name": self.model.engine}

    def prediction(self) -> dict:
        """웹 `Prediction`으로 검증할 실행기 출력(복사본)."""
        return json.loads(json.dumps(self.payload))

    def detections(self) -> dict:
        """설명 파이프라인 입력 `detections`(02 §4)."""
        if self.measurements is None:
            raise EngineResultError("루미 측정을 저장하지 못해 장면 설명을 시작하지 않았어요.")
        return detections_from_measurements(self.measurements, self.model.model_id)
