# -*- coding: utf-8 -*-
"""
会话存储与逐轮续写引擎。

关键设计
========
1. 每个会话持有自己的 ``np.random.RandomState(seed)``，抽样随机流只属于该会话，
   与它在某一轮里和多少条别的会话合批无关 —— 这是“单跑/混跑一致”的根保证。
2. 每一轮推进只调用一次 ``MODEL.forward_batch``（即一次合批前向），
   批量大小 = 当前仍未完成的会话数。
3. 每个已输出位置都完整留档：候选概率分布、抽样值 u、选中的 token，
   网页端可按位置回查；尚未生成的位置标记为 pending。
4. 所有读写由一把锁保护，支持续写途中加入第二条会话。
"""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np

from .model import MODEL, VOCAB_SIZE

MAX_LENGTH = 512


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class PositionRecord:
    """单个已输出位置的留档。"""

    position: int
    kind: str                      # "prompt"（给定提示）或 "generated"（抽样生成）
    token: int                     # 该位置上的 token
    probs: np.ndarray              # 该位置做预测时的候选概率分布（和为 1）
    sample: float | None = None    # 抽样值 u in [0,1)，提示位置为 None
    chosen: int | None = None      # 由 u 命中的 token，提示位置为 None

    def to_json(self) -> dict:
        return {
            "position": self.position,
            "kind": self.kind,
            "token": int(self.token),
            "probs": [float(x) for x in self.probs],
            "sample": None if self.sample is None else float(self.sample),
            "chosen": None if self.chosen is None else int(self.chosen),
        }


@dataclass
class Session:
    sid: str
    seed: int
    max_length: int
    prompt: list[int]
    rng: np.random.RandomState
    hidden: np.ndarray
    last_token: int
    records: list[PositionRecord] = field(default_factory=list)
    created_at: str = field(default_factory=_utc_now)
    # 统计该会话被合批推进的轮数（每轮恰好一次合批前向）。
    rounds: int = 0

    @property
    def generated_count(self) -> int:
        return sum(1 for r in self.records if r.kind == "generated")

    @property
    def total_positions(self) -> int:
        return len(self.records)

    @property
    def is_done(self) -> bool:
        return self.generated_count >= self.max_length

    def tokens(self) -> list[int]:
        return [r.token for r in self.records]

    def summary(self) -> dict:
        return {
            "sid": self.sid,
            "seed": self.seed,
            "prompt": list(self.prompt),
            "max_length": self.max_length,
            "generated": self.generated_count,
            "done": self.is_done,
            "rounds": self.rounds,
            "tokens": self.tokens(),
            "created_at": self.created_at,
        }


def sample_token(probs: np.ndarray, rng: np.random.RandomState) -> tuple[float, int]:
    """
    按给定概率分布抽样一个 token。

    抽样值 u ~ Uniform[0,1)，再在累积分布上做 searchsorted 命中区间。
    返回 (u, chosen)，u 一并留档供网页回查“当时怎么抽中的”。
    """
    u = float(rng.random_sample())
    cdf = np.cumsum(probs)
    chosen = int(np.searchsorted(cdf, u, side="left"))
    # 数值兜底：u 理论上严格小于 1，这里防止极端舍入导致越界。
    if chosen >= VOCAB_SIZE:
        chosen = VOCAB_SIZE - 1
    return u, chosen


class SessionStore:
    """进程内会话存储 + 合批续写引擎（线程安全）。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sessions: dict[str, Session] = {}
        self._order: list[str] = []
        # 全局观测：每轮合批前向的批量大小，便于自测/审计。
        self.batch_log: list[dict] = []

    # ------------------------------------------------------------------ #
    # 会话管理
    # ------------------------------------------------------------------ #
    def create_session(self, prompt: list[int], seed: int, length: int) -> Session:
        with self._lock:
            sid = uuid.uuid4().hex[:12]
            rng = np.random.RandomState(seed)
            # 提示词立刻吃掉（批量大小为 1 的同一前向入口），得到初始隐状态。
            hidden, prompt_probs = MODEL.feed_prompt(prompt)
            session = Session(
                sid=sid,
                seed=seed,
                max_length=length,
                prompt=list(prompt),
                rng=rng,
                hidden=hidden,
                last_token=prompt[-1],
            )
            for pos, (tok, probs) in enumerate(zip(prompt, prompt_probs)):
                session.records.append(
                    PositionRecord(position=pos, kind="prompt", token=int(tok), probs=probs)
                )
            self._sessions[sid] = session
            self._order.append(sid)
            return session

    def get(self, sid: str) -> Session:
        with self._lock:
            if sid not in self._sessions:
                raise KeyError(sid)
            return self._sessions[sid]

    def list_sessions(self) -> list[Session]:
        with self._lock:
            return [self._sessions[sid] for sid in self._order]

    def inspect_position(self, sid: str, position: int) -> dict:
        with self._lock:
            if sid not in self._sessions:
                raise KeyError(sid)
            session = self._sessions[sid]
            if position < 0:
                raise ValueError("position must be >= 0")
            if position >= session.total_positions:
                return {
                    "sid": sid,
                    "position": position,
                    "status": "pending",
                    "total_positions": session.total_positions,
                }
            record = session.records[position]
            payload = record.to_json()
            payload["sid"] = sid
            payload["status"] = "ready"
            payload["total_positions"] = session.total_positions
            return payload

    # ------------------------------------------------------------------ #
    # 逐轮合批推进
    # ------------------------------------------------------------------ #
    def advance(self) -> dict:
        """
        推进一轮：所有未完成会话各生成一个 token。

        整轮只做一次合批前向（MODEL.forward_batch）。
        返回本轮摘要，含参与会话与实际批量大小。
        """
        with self._lock:
            active = [self._sessions[sid] for sid in self._order if not self._sessions[sid].is_done]
            if not active:
                return {
                    "advanced": 0,
                    "batch_size": 0,
                    "sessions": [],
                    "message": "no active session",
                }

            tokens = np.asarray([s.last_token for s in active], dtype=np.int64)
            hidden = np.stack([s.hidden for s in active])

            # —— 本轮唯一一次模型前向（合批） ——
            logits, probs, new_hidden = MODEL.forward_batch(tokens, hidden)

            advanced_sids = []
            for i, session in enumerate(active):
                row_probs = probs[i]
                u, chosen = sample_token(row_probs, session.rng)
                position = session.total_positions
                session.records.append(
                    PositionRecord(
                        position=position,
                        kind="generated",
                        token=chosen,
                        probs=row_probs.copy(),
                        sample=u,
                        chosen=chosen,
                    )
                )
                session.hidden = new_hidden[i].copy()
                session.last_token = chosen
                session.rounds += 1
                advanced_sids.append(session.sid)

            self.batch_log.append(
                {
                    "round": len(self.batch_log),
                    "batch_size": len(active),
                    "sessions": list(advanced_sids),
                    "at": _utc_now(),
                }
            )
            return {
                "advanced": len(active),
                "batch_size": len(active),
                "sessions": advanced_sids,
            }


# 进程级单例存储。
STORE = SessionStore()
