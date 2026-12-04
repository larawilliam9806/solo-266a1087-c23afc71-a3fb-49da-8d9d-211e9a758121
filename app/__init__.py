# -*- coding: utf-8 -*-
"""
Flask 应用：随机续写 + 抽样回查 + 概率阈值待选。

API 一览
========
GET  /                      单页前端
GET  /healthz               健康检查
POST /api/sessions          创建会话 {prompt, seed, length, threshold?}
GET  /api/sessions          会话列表
GET  /api/sessions/<sid>    会话详情（含全部位置摘要）
GET  /api/sessions/<sid>/positions/<pos>   回查某位置；待选位置返回 waiting
GET  /api/pending           所有待选位置（可跨请求查看/确认）
GET  /api/pending/<pid>     查看某待选位置的候选分布（?recompute=1 强制重算）
POST /api/pending/<pid>/resolve   确认某待选位置 {mode, token?}
POST /api/advance           推进一轮（一次合批前向；待选会话跳过）
GET  /api/batches           历轮合批记录（审计用）
"""

from __future__ import annotations

import math
import os

from flask import Flask, jsonify, render_template, request

from .model import VOCAB_SIZE
from .store import (
    MAX_LENGTH,
    PendingConflict,
    STORE,
    ForwardUnavailable,
    StoreError,
)

app = Flask(__name__, template_folder="templates", static_folder="static")

# 仅自测使用的故障注入入口；默认关闭，生产 Compose 不设置该环境变量。
ALLOW_TEST_HOOKS = os.environ.get("ALLOW_TEST_HOOKS") == "1"


class ApiError(Exception):
    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status = status


@app.errorhandler(ApiError)
def handle_api_error(err: ApiError):
    return jsonify({"error": err.message}), err.status


@app.errorhandler(PendingConflict)
def handle_pending_conflict(err: PendingConflict):
    return (
        jsonify({"error": str(err), "status": "conflict", "retryable": False}),
        409,
    )


@app.errorhandler(ForwardUnavailable)
def handle_forward_unavailable(err: ForwardUnavailable):
    return (
        jsonify(
            {
                "error": f"forward recompute failed: {err}",
                "status": "forward_failed",
                "retryable": True,
            }
        ),
        503,
    )


@app.errorhandler(StoreError)
def handle_store_error(err: StoreError):
    return jsonify({"error": str(err)}), 400


@app.errorhandler(KeyError)
def handle_key_error(err: KeyError):
    return jsonify({"error": f"not found: {err.args[0]}", "status": "not_found"}), 404


def _parse_payload() -> dict:
    if not request.is_json:
        raise ApiError("request body must be application/json")
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        raise ApiError("request body must be a JSON object")
    return data


def _parse_prompt(raw) -> list[int]:
    if not isinstance(raw, list) or not raw:
        raise ApiError("prompt must be a non-empty array of token ids")
    prompt: list[int] = []
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, int):
            raise ApiError("prompt tokens must be integers")
        if not 0 <= item < VOCAB_SIZE:
            raise ApiError(f"token {item} out of range [0, {VOCAB_SIZE - 1}]")
        prompt.append(item)
    return prompt


def _parse_seed(raw) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ApiError("seed must be an integer")
    return raw


def _parse_length(raw) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ApiError("length must be an integer")
    if not 1 <= raw <= MAX_LENGTH:
        raise ApiError(f"length must be in [1, {MAX_LENGTH}]")
    return raw


def _parse_threshold(raw) -> float | None:
    """阈值可省略（None = 不设阈值）；给出时必须是 [0,1] 内的有限数。"""
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ApiError("threshold must be a number in [0, 1]")
    value = float(raw)
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ApiError("threshold must be a finite number in [0, 1]")
    return value


@app.get("/")
def index():
    return render_template("index.html", vocab_size=VOCAB_SIZE, max_length=MAX_LENGTH)


@app.get("/healthz")
def healthz():
    return jsonify({"status": "ok"})


@app.post("/api/sessions")
def create_session():
    data = _parse_payload()
    prompt = _parse_prompt(data.get("prompt"))
    seed = _parse_seed(data.get("seed"))
    length = _parse_length(data.get("length"))
    threshold = _parse_threshold(data.get("threshold"))
    session = STORE.create_session(
        prompt=prompt, seed=seed, length=length, threshold=threshold
    )
    return jsonify(session.summary()), 201


@app.get("/api/sessions")
def list_sessions():
    return jsonify({"sessions": [s.summary() for s in STORE.list_sessions()]})


@app.get("/api/sessions/<sid>")
def session_detail(sid: str):
    session = STORE.get(sid)
    return jsonify(
        {
            **session.summary(),
            "positions": [r.to_json() for r in session.records],
        }
    )


@app.get("/api/sessions/<sid>/positions/<int:position>")
def inspect_position(sid: str, position: int):
    try:
        return jsonify(STORE.inspect_position(sid, position))
    except ValueError as err:
        raise ApiError(str(err))


@app.get("/api/pending")
def list_pending():
    return jsonify({"pending": STORE.list_pending()})


@app.get("/api/pending/<pending_id>")
def inspect_pending(pending_id: str):
    force = request.args.get("recompute", "").lower() in ("1", "true", "yes")
    return jsonify(STORE.inspect_pending(pending_id, force_recompute=force))


@app.post("/api/pending/<pending_id>/resolve")
def resolve_pending(pending_id: str):
    data = _parse_payload()
    mode = data.get("mode")
    token = data.get("token")
    try:
        payload = STORE.resolve_pending(pending_id, mode=mode, token=token)
    except ValueError as err:
        raise ApiError(str(err))
    return jsonify(payload)


@app.post("/api/advance")
def advance():
    return jsonify(STORE.advance())


@app.get("/api/batches")
def batches():
    with STORE._lock:
        return jsonify({"batches": list(STORE.batch_log)})


@app.post("/api/_test/forward-fail")
def test_forward_fail():
    """
    自测专用：让接下来的 count 次“重算前向”失败，用来验证
    “重算失败后待选位置保持原样、可在原位置重试”。
    必须显式设置环境变量 ALLOW_TEST_HOOKS=1 才会注册生效。
    """
    if not ALLOW_TEST_HOOKS:
        raise ApiError("test hooks are disabled", 403)
    data = _parse_payload()
    count = data.get("count", 1)
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ApiError("count must be a non-negative integer")
    STORE.forward_fail_remaining = count
    return jsonify({"forward_fail_remaining": STORE.forward_fail_remaining})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    app.run(host="0.0.0.0", port=port)
