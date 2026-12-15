"""웹 요청의 접근 제어, 캐시 정책과 저장소 오류 응답."""

import base64
import logging
import os
import secrets
import sqlite3
from urllib.parse import urlparse

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

logger = logging.getLogger(__name__)


def install_middleware(app: FastAPI):
    @app.exception_handler(sqlite3.OperationalError)
    async def database_error(request: Request, exc: sqlite3.OperationalError):
        logger.error("Database operation failed", exc_info=exc)
        code = getattr(exc, "sqlite_errorcode", 0) & 255
        if code in (sqlite3.SQLITE_IOERR, sqlite3.SQLITE_CANTOPEN):
            return JSONResponse(
                {"detail": "영상 저장소에 접근할 수 없습니다. 드라이브 연결을 확인한 뒤 다시 시도해 주세요."},
                status_code=503,
            )
        return JSONResponse({"detail": "영상 데이터베이스 요청을 처리하지 못했습니다."}, status_code=500)

    @app.middleware("http")
    async def protect(request: Request, call_next):
        path = request.url.path
        if request.method in ("POST", "PUT", "DELETE", "PATCH"):
            origin = request.headers.get("origin")
            if origin and urlparse(origin).netloc != request.headers.get("host"):
                return JSONResponse({"detail": "허용되지 않은 요청입니다."}, status_code=403)
        password = os.getenv("LUMI_PASSWORD", "")
        if password and path != "/health" and not path.startswith("/worker-media/"):
            auth = request.headers.get("authorization", "")
            valid = False
            try:
                if auth.startswith("Basic "):
                    decoded = base64.b64decode(auth[6:], validate=True).decode("utf-8")
                    user, supplied = decoded.split(":", 1)
                    valid = secrets.compare_digest(
                        user, os.getenv("LUMI_USERNAME", "lumi")
                    ) and secrets.compare_digest(supplied, password)
            except (ValueError, UnicodeError):
                pass
            if not valid:
                return Response(
                    status_code=401, headers={"WWW-Authenticate": 'Basic realm="LUMI", charset="UTF-8"'}
                )
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-Frame-Options"] = "DENY"
        # Only the file import worker may read cross-origin video responses.
        connections = "'self'"
        if path == "/assets/library/video-worker.js":
            connections += " https: http:"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' blob: data:; media-src 'self' blob:; "
            f"connect-src {connections}; font-src 'self'; "
            "frame-src https://www.youtube-nocookie.com; frame-ancestors 'none'"
        )
        if path.startswith(("/api/", "/worker-media/")):
            response.headers["Cache-Control"] = "no-store"
        elif path == "/" or (path.startswith("/assets/") and path.endswith((".js", ".css"))):
            response.headers["Cache-Control"] = "no-cache"
        return response
