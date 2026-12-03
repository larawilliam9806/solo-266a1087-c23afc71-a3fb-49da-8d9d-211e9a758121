# -*- coding: utf-8 -*-
"""
Flask 应用：随机续写 + 抽样回查。

API 一览
========
GET  /                      单页前端
GET  /healthz               健康检查
POST /api/sessions          创建会话 {prompt, seed, length}
GET  /api/sessions          会话列表
GET  /api/sessions/<sid>    会话详情（含全部位置摘要）
GET  /api/sessions/<sid>/positions/<pos>   回查某位置的概率/抽样值/选中 token
POST /api/advance           推进一轮（所有未完成会话一次合批前向）
GET  /api/batches           历轮合批记录（审计用）
"""

from __future__ import annotations

import os

from flask import Flask, jsonify, render_template, request

from .model import VOCAB_SIZE
from .store import MAX_LENGTH, STORE

app = Flask(__name__, template_folder="templates", static_folder="static")


class ApiError(Exception):
    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status = status


@app.errorhandler(ApiError)
def handle_api_error(err: ApiError):
    return jsonify({"error": err.message}), err.status


@app.errorhandler(KeyError)
def handle_key_error(err: KeyError):
    return jsonify({"error": f"session not found: {err.args[0]}"}), 404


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
    session = STORE.create_session(prompt=prompt, seed=seed, length=length)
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


@app.post("/api/advance")
def advance():
    return jsonify(STORE.advance())


@app.get("/api/batches")
def batches():
    with STORE._lock:
        return jsonify({"batches": list(STORE.batch_log)})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    app.run(host="0.0.0.0", port=port)
