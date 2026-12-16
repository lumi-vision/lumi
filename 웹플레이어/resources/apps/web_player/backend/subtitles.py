import re
from html import escape

TIME = re.compile(r"(?P<h>\d{2,}):(?P<m>[0-5]\d):(?P<s>[0-5]\d)[,.](?P<ms>\d{3})")


def seconds(value: str) -> float:
    match = TIME.fullmatch(value.strip())
    if not match:
        raise ValueError("자막 시간 형식을 확인해 주세요.")
    return int(match["h"]) * 3600 + int(match["m"]) * 60 + int(match["s"]) + int(match["ms"]) / 1000


def timestamp(value: float) -> str:
    if value < 0:
        raise ValueError("자막 시간은 0 이상이어야 합니다.")
    total = round(value * 1000)
    hours, rest = divmod(total, 3600000)
    minutes, rest = divmod(rest, 60000)
    secs, ms = divmod(rest, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{ms:03d}"


def normalize(text: str) -> str:
    text = text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n").strip()
    if len(text.encode("utf-8")) > 2 * 1024 * 1024:
        raise ValueError("자막 파일은 2 MB 이하로 올려 주세요.")
    lines = text.split("\n")
    if lines and lines[0].startswith("WEBVTT"):
        lines = lines[1:]
    blocks = re.split(r"\n\s*\n", "\n".join(lines).strip())
    cues = []
    for block in blocks:
        parts = block.strip().splitlines()
        if not parts or parts[0].startswith(("NOTE", "STYLE", "REGION")):
            continue
        time_index = next((i for i, line in enumerate(parts[:2]) if "-->" in line), None)
        if time_index is None:
            continue
        left, right = parts[time_index].split("-->", 1)
        end_fields = right.split()
        if not end_fields:
            raise ValueError("자막 종료 시각을 입력해 주세요.")
        end_text = end_fields[0]
        def expand(value):
            return "00:" + value if value.count(":") == 1 else value
        start, end = seconds(expand(left.strip())), seconds(expand(end_text))
        if end <= start:
            raise ValueError("자막 종료 시간은 시작 시간보다 늦어야 합니다.")
        caption = "\n".join(parts[time_index + 1:]).strip()
        if caption:
            cues.append(f"{timestamp(start)} --> {timestamp(end)}\n{caption}")
    if not cues:
        raise ValueError("시간 정보가 있는 자막을 찾지 못했습니다.")
    return "WEBVTT\n\n" + "\n\n".join(cues) + "\n"


def from_segments(segments: list[dict]) -> str:
    cues = []
    for segment in segments:
        start, end = float(segment["start"]), float(segment["end"])
        if end <= start or start < 0:
            raise ValueError("자막 시간 범위가 올바르지 않습니다.")
        cues.append(f'{timestamp(start)} --> {timestamp(end)}\n{escape(str(segment["text"]), quote=False)}')
    return normalize("WEBVTT\n\n" + "\n\n".join(cues))
