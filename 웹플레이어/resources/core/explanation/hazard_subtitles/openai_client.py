"""OpenAI Responses API 클라이언트: 장면 설명(VLM)·건너뛰기 자막 문장·질의응답 답변이 함께 쓴다(M7).

환경변수 이름과 기본값은 웹플레이어 챗봇(web_player README, .env.example)과 같다.
- 키: ``OPENAI_API_KEY``(루트 .env). 비어 있으면 ``LUMI_OPENAI_ENV_FILE``이 가리키는 .env 파일의 ``OPENAI_API_KEY``.
- 모델: ``LUMI_OPENAI_MODEL``. 비어 있으면 pipeline.yaml ``vlm.openai_model``(기본 gpt-4.1-mini).
- 일일 요청 한도: ``LUMI_HAZARD_CHAT_DAILY_REQUESTS``(기본 30). 장면 설명·앞뒤 장면 캡션·자막 문장·챗봇 답변이
  이 MCP 서버의 카운터 하나(``DailyQuota``)를 같이 쓴다. 웹플레이어는 OpenAI를 직접 부르지 않고 이 서버를 거친다.

키를 지키는 규칙: 키는 Authorization 헤더에만 넣는다. repr·오류 메시지·로그에 키를 넣지 않는다.
OpenAI 오류 응답 본문은 읽어서 옮기지 않는다(잘못된 키 오류에는 키 일부가 들어 있다).
자동 재시도·모델 바꾸기·대체 문구는 하지 않는다. 실패는 OpenAIError로 올린다.

HTTP 200인데 쓸 수 없는 응답(출력 토큰 한도에 걸려 잘림, 거절, 빈 답, JSON이 아님)은 서버 로그(``lumi.openai``)에
한 줄을 남긴다: 실패 종류·모델·응답 상태·이유·입력/출력 토큰 수·출력 한도만. 응답 본문·키는 남기지 않는다.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import re
import sqlite3
import threading
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx2 as httpx
from dotenv import dotenv_values

from shared.config import project_path

OPENAI_URL = "https://api.openai.com/v1/responses"
DEFAULT_DAILY_REQUESTS = 30          # 웹플레이어 LUMI_HAZARD_CHAT_DAILY_REQUESTS 기본값과 같다
MAX_DAILY_REQUESTS = 10000
USAGE_FILE = "openai_usage.sqlite3"  # LUMI_DATA_DIR 아래
MAX_RESPONSE_BYTES = 256 * 1024
MODEL_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,99}$")
KEY_MISSING = "OpenAI API 키(OPENAI_API_KEY)를 루트 .env에 넣은 뒤 MCP 서버를 다시 시작하세요."
FORMAT_ERROR = "OpenAI 응답 형식이 올바르지 않습니다."
TOKEN_LIMIT_ERROR = "OpenAI 답변이 출력 토큰 한도({limit}토큰)에 걸려 중간에 잘렸습니다."
INCOMPLETE_ERROR = "OpenAI 답변이 끝까지 만들어지지 않았습니다(이유: {reason})."
REFUSAL_ERROR = "OpenAI가 답변을 거절했습니다."
EMPTY_ERROR = "OpenAI 응답에 답변 문장이 없습니다."
JSON_ERROR = "OpenAI 답변이 요청한 JSON 형식이 아닙니다."
# 로그에 옮기는 응답 값(상태·이유)은 짧은 영문 코드일 때만. 그 밖의 값은 "?"로 남긴다.
_CODE = re.compile(r"^[a-z_]{1,40}$")
logger = logging.getLogger("lumi.openai")
# 테스트가 실제 네트워크 대신 쓸 전송 계층(테스트에서 차단용으로 바꿔 둔다). 운영에서는 None.
TRANSPORT_OVERRIDE: httpx.AsyncBaseTransport | None = None


class OpenAIError(ValueError):
    """키 없음·한도·시간 초과·HTTP 오류·형식 오류. 메시지에 키나 응답 본문을 넣지 않는다.

    kind: 응답을 쓰지 못한 종류(incomplete·refusal·empty·json·shape·too_large·not_json). 요청 전 오류는 None.
    """

    def __init__(self, message: str, kind: str | None = None) -> None:
        super().__init__(message)
        self.kind = kind


def _code(value: Any) -> str:
    return value if isinstance(value, str) and _CODE.fullmatch(value) else "?"


def _tokens(data: Any) -> tuple[Any, Any]:
    usage = data.get("usage") if isinstance(data, dict) else None
    if not isinstance(usage, dict):
        return "?", "?"
    return tuple(value if isinstance(value, int) and not isinstance(value, bool) else "?"
                 for value in (usage.get("input_tokens"), usage.get("output_tokens")))


def response_failure(kind: str, message: str, *, model: str, max_output_tokens: int, data: Any = None,
                     reason: Any = None) -> OpenAIError:
    """쓰지 못한 응답을 로그 한 줄로 남기고 OpenAIError로. 본문·키는 로그에 넣지 않는다."""
    status = _code(data.get("status")) if isinstance(data, dict) else "?"
    input_tokens, output_tokens = _tokens(data)
    logger.warning("OpenAI 응답을 쓰지 못함: 종류=%s 모델=%s 상태=%s 이유=%s 입력토큰=%s 출력토큰=%s 출력한도=%s",
                   kind, model, status, _code(reason) if reason is not None else "-", input_tokens, output_tokens,
                   max_output_tokens)
    return OpenAIError(message, kind)



def relay_config():
    path = Path(__file__).resolve().parents[3] / "relay.json"
    if not path.is_file():
        return None
    config = json.loads(path.read_text(encoding="utf8"))
    if not re.fullmatch(r"https://[a-z0-9]+\.lambda-url\.ap-southeast-2\.on\.aws", config["url"]):
        raise OpenAIError("잘못된 중계 주소입니다.")
    return config


async def relay_post(config, operation, text, images, timeout):
    import time
    from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF
    from cryptography.hazmat.primitives import hashes

    if time.time() >= config["until"]:
        raise OpenAIError("공모전 AI 이용 기간이 끝났습니다. 영상 분석과 보정은 계속 사용할 수 있습니다.")
    demo = config.get("mode") == "public-demo"
    context = b"lumi-public-demo-v1" if demo else b"lumi-private-relay-v1"
    endpoint = "/v1/demo" if demo else "/v1/lumi"
    client_key = X25519PrivateKey.generate()
    peer = X25519PublicKey.from_public_bytes(bytes.fromhex(config["public"]))
    key = HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=context).derive(client_key.exchange(peer))
    box = AESGCM(key)
    body = {"op":operation, "input":json.loads(text), "time":int(time.time()),
            "jpeg":[base64.b64encode(frame).decode("ascii") for frame in images]}
    if not demo:
        body["ticket"] = config["ticket"]
    iv = os.urandom(12)
    raw = client_key.public_key().public_bytes_raw() + iv + box.encrypt(
        iv, json.dumps(body,ensure_ascii=False).encode("utf8"), context)
    try:
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=False) as client:
            reply = await client.post(config["url"] + endpoint, content=raw,
                                      headers={"Content-Type":"application/octet-stream"})
    except httpx.RequestError:
        raise OpenAIError("루미 AI 중계 서버에 연결할 수 없습니다. 네트워크를 확인해 주세요.") from None
    errors = {402:"공모전 AI 사용 예산을 모두 사용했습니다.",403:"공모전 연결 정보와 PC 시계를 확인해 주세요.",
              410:"공모전 AI 이용 기간이 끝났습니다.",413:"장면 데이터가 너무 큽니다.",
              422:"지원되지 않는 장면 설명 또는 질문 형식입니다.",429:"요청이 많습니다. 잠시 후 다시 시도해 주세요."}
    if reply.status_code != 200:
        raise OpenAIError(errors.get(reply.status_code,"루미 AI 중계 서버가 응답하지 않습니다."))
    try:
        raw = reply.content
        return httpx.Response(200, content=box.decrypt(raw[:12], raw[12:], context))
    except Exception:
        raise OpenAIError("루미 AI 응답을 확인할 수 없습니다.") from None

def openai_key() -> str:
    """OPENAI_API_KEY, 없으면 LUMI_OPENAI_ENV_FILE 파일의 OPENAI_API_KEY. 둘 다 없으면 빈 문자열."""
    relay = relay_config()
    if relay:
        return "lumi-relay"
    key = os.getenv("OPENAI_API_KEY", "").strip()
    if key:
        return key
    env_file = os.getenv("LUMI_OPENAI_ENV_FILE", "").strip()
    if not env_file:
        return ""
    path = project_path(env_file)
    try:
        values = dotenv_values(path) if path.is_file() else None
    except (OSError, UnicodeDecodeError):
        values = None
    if values is None:
        raise OpenAIError("LUMI_OPENAI_ENV_FILE이 가리키는 .env 파일을 읽지 못했습니다.")
    return (values.get("OPENAI_API_KEY") or "").strip()


def openai_model(default: str) -> str:
    """LUMI_OPENAI_MODEL, 비어 있으면 설정 파일 값."""
    return os.getenv("LUMI_OPENAI_MODEL", "").strip() or default


def daily_limit() -> int:
    if relay_config():
        return 10000
    raw = os.getenv("LUMI_HAZARD_CHAT_DAILY_REQUESTS", "").strip() or str(DEFAULT_DAILY_REQUESTS)
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if not 1 <= value <= MAX_DAILY_REQUESTS:
        raise OpenAIError(f"LUMI_HAZARD_CHAT_DAILY_REQUESTS는 1~{MAX_DAILY_REQUESTS} 사이 정수여야 합니다.")
    return value


def _today() -> str:
    return datetime.now(timezone.utc).date().isoformat()   # 기존 위험 자막 서비스와 같은 UTC 날짜


class DailyQuota:
    """OpenAI 요청마다 1회 차감하는 일일 카운터(SQLite). 같은 파일을 쓰는 프로세스끼리도 한도를 나눠 쓴다."""

    def __init__(self, path: Path, limit: int) -> None:
        if not 1 <= limit <= MAX_DAILY_REQUESTS:
            raise OpenAIError(f"일일 OpenAI 요청 한도는 1~{MAX_DAILY_REQUESTS}회여야 합니다.")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path, self.limit = path, limit
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None, timeout=10)
        self._db.execute("CREATE TABLE IF NOT EXISTS usage (day TEXT PRIMARY KEY, requests INTEGER NOT NULL)")

    def consume(self) -> None:
        day = _today()
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")      # 다른 프로세스와도 읽기-증가를 한 번에
            try:
                self._db.execute("INSERT OR IGNORE INTO usage VALUES (?, 0)", (day,))
                used = self._db.execute("SELECT requests FROM usage WHERE day=?", (day,)).fetchone()[0]
                if used >= self.limit:
                    raise OpenAIError(f"오늘의 OpenAI 요청 한도({self.limit}회)에 도달했습니다. 자동 재시도하지 않습니다.")
                self._db.execute("UPDATE usage SET requests=requests+1 WHERE day=?", (day,))
                self._db.execute("COMMIT")
            except BaseException:
                self._db.execute("ROLLBACK")
                raise

    def used(self) -> int:
        with self._lock:
            row = self._db.execute("SELECT requests FROM usage WHERE day=?", (_today(),)).fetchone()
        return row[0] if row else 0

    def close(self) -> None:
        with self._lock:
            self._db.close()


def image_part(image: bytes, detail: str) -> dict[str, str]:
    return {"type": "input_image", "image_url": "data:image/jpeg;base64," + base64.b64encode(image).decode("ascii"),
            "detail": detail}


class OpenAIResponses:
    """Responses API 한 번 = 요청 한 번. 한도 차감은 호출하는 쪽(before_request·_consume_request)이 먼저 한다."""

    def __init__(self, api_key: str, model: str, *, timeout: float,
                 transport: httpx.AsyncBaseTransport | None = None) -> None:
        if not api_key:
            raise OpenAIError(KEY_MISSING)
        if any(not 33 <= ord(char) <= 126 for char in api_key):
            raise OpenAIError("OpenAI API 키 형식이 올바르지 않습니다. 루트 .env의 OPENAI_API_KEY를 확인하세요.")
        if not MODEL_PATTERN.fullmatch(model or ""):
            raise OpenAIError("OpenAI 모델 이름이 올바르지 않습니다. LUMI_OPENAI_MODEL 또는 vlm.openai_model을 확인하세요.")
        self._api_key = api_key
        self.model = model
        self.timeout = timeout
        self.transport = transport

    def __repr__(self) -> str:
        return f"OpenAIResponses(model={self.model!r})"

    async def complete(self, instructions: str, user_text: str, *, max_output_tokens: int, temperature: float,
                   images: Sequence[bytes] = (), image_detail: str = "low",
                   schema: dict[str, Any] | None = None, schema_name: str = "output", strict: bool = True) -> str:
        response = await self._post(instructions, user_text, max_output_tokens=max_output_tokens,
                                    temperature=temperature, images=images, image_detail=image_detail,
                                    schema=schema, schema_name=schema_name, strict=strict)
        text, _ = self._read(response, max_output_tokens)
        return text

    async def _post(self, instructions: str, user_text: str, *, max_output_tokens: int, temperature: float,
                    images: Sequence[bytes], image_detail: str, schema: dict[str, Any] | None, schema_name: str,
                    strict: bool) -> httpx.Response:
        """요청 한 번. HTTP 200이 아니면 OpenAIError(본문은 읽지 않는다)."""
        relay = relay_config()
        if relay is not None:
            return await relay_post(relay, schema_name if schema is not None else "caption",
                                    user_text, images, self.timeout)
        if self._api_key == "lumi-relay":
            raise OpenAIError("중계 연결 파일을 찾을 수 없습니다.")
        content = [{"type": "input_text", "text": user_text}, *(image_part(image, image_detail) for image in images)]
        body: dict[str, Any] = {
            "model": self.model, "instructions": instructions, "input": [{"role": "user", "content": content}],
            "max_output_tokens": max_output_tokens, "temperature": temperature, "store": False,
        }
        if schema is not None:
            body["text"] = {"format": {"type": "json_schema", "name": schema_name, "schema": schema, "strict": strict}}
        try:
            async with httpx.AsyncClient(timeout=self.timeout, transport=self.transport or TRANSPORT_OVERRIDE,
                                         follow_redirects=False) as client:
                response = await client.post(OPENAI_URL, json=body,
                                             headers={"Authorization": f"Bearer {self._api_key}"})
        except httpx.TimeoutException:
            raise OpenAIError(f"OpenAI 응답 시간이 초과되었습니다({self.timeout:g}초). 자동 재시도하지 않습니다.") from None
        except httpx.RequestError:
            raise OpenAIError("OpenAI에 연결하지 못했습니다. 네트워크를 확인하세요.") from None
        if response.status_code == 429:
            raise OpenAIError("OpenAI 사용 한도(요청 속도 또는 크레딧)에 걸렸습니다. 자동 재시도하지 않습니다.")
        if response.status_code in (401, 403):
            raise OpenAIError(f"OpenAI가 요청을 거부했습니다(HTTP {response.status_code}). 키와 권한을 확인하세요.")
        if response.status_code != 200:
            raise OpenAIError(f"OpenAI 요청 실패(HTTP {response.status_code}). 모델 이름과 요청 형식을 확인하세요.")
        return response

    def _read(self, response: httpx.Response, max_output_tokens: int) -> tuple[str, Any]:
        """200 응답 → (답변 문장, 응답 JSON). 쓸 수 없으면 종류를 로그 한 줄로 남기고 OpenAIError."""
        def failed(kind, message, data=None, reason=None):
            return response_failure(kind, message, model=self.model, max_output_tokens=max_output_tokens,
                                    data=data, reason=reason)

        if len(response.content) > MAX_RESPONSE_BYTES:
            raise failed("too_large", FORMAT_ERROR)
        try:
            data = response.json()
        except ValueError:
            raise failed("not_json", FORMAT_ERROR) from None
        if not isinstance(data, dict):
            raise failed("shape", FORMAT_ERROR)
        if data.get("status") == "incomplete":
            # 출력 토큰 한도에 걸리면 HTTP 200에 status "incomplete", incomplete_details.reason "max_output_tokens"
            details = data.get("incomplete_details")
            reason = details.get("reason") if isinstance(details, dict) else None
            message = (TOKEN_LIMIT_ERROR.format(limit=max_output_tokens) if reason == "max_output_tokens"
                       else INCOMPLETE_ERROR.format(reason=_code(reason)))
            raise failed("incomplete", message, data, reason)
        try:
            if data.get("status") != "completed" or not isinstance(data["output"], list):
                raise ValueError
            parts = []
            for item in data["output"]:
                if not isinstance(item, dict):
                    raise ValueError
                if item.get("type") != "message":
                    continue
                for part in item["content"]:
                    if not isinstance(part, dict):
                        raise ValueError
                    if part.get("type") == "refusal":
                        raise failed("refusal", REFUSAL_ERROR, data)
                    if part.get("type") == "output_text":
                        if not isinstance(part["text"], str):
                            raise ValueError
                        parts.append(part["text"])
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            if isinstance(exc, OpenAIError):
                raise
            raise failed("shape", FORMAT_ERROR, data) from None
        text = "".join(parts)
        if not text.strip():
            raise failed("empty", EMPTY_ERROR, data)
        return text, data

    async def complete_json(self, instructions: str, payload: Any, *, schema: dict[str, Any], schema_name: str,
                   max_output_tokens: int, temperature: float, images: Sequence[bytes] = (),
                   image_detail: str = "low", strict: bool = True) -> Any:
        """구조화 출력(json_schema). 입력 payload는 JSON 문자열로 보낸다."""
        response = await self._post(instructions, json.dumps(payload, ensure_ascii=False),
                                    max_output_tokens=max_output_tokens, temperature=temperature, images=images,
                                    image_detail=image_detail, schema=schema, schema_name=schema_name, strict=strict)
        text, data = self._read(response, max_output_tokens)
        try:
            return json.loads(text)
        except ValueError:
            raise response_failure("json", JSON_ERROR, model=self.model, max_output_tokens=max_output_tokens,
                                   data=data) from None
