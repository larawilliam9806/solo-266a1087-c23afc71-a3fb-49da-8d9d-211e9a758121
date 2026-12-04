# -*- coding: utf-8 -*-
"""
会话存储与逐轮续写引擎。

关键设计
========
1. 每个会话持有自己的 ``np.random.RandomState(seed)``，抽样随机流只属于该会话，
   与它在某一轮里和多少条别的会话合批无关 —— 这是“单跑/混跑一致”的根保证。
2. 每一轮推进只调用一次 ``MODEL.forward_batch``（即一次合批前向），
   批量大小 = 当前未完成、且没有停在待选状态的会话数。
3. 每个已输出位置都完整留档：候选概率分布、抽样值 u、选中的 token 与选择方式，
   网页端可按位置回查；尚未生成的位置标记为 pending。
4. 概率阈值（可选）：某一步最高候选概率严格低于阈值时，会话先停在“待选”状态，
   保留当时的输出（隐状态、最后 token）与随机数进度；工程师可在该位置
   手动选 token（不消耗随机数），或按原规则继续抽样。
5. 服务跨请求最多暂存一个待选位置的前向结果；其余待选位置仍可查看与确认，
   只是查看/确认时要按当时的状态重算一次前向。若重算失败，待选状态原样保留，
   可在同一个待选位置重试。
6. 确认绑定具体的待选位置（pending_id）。同一位置重复确认、或确认已过期的
   位置，一律返回冲突；确认不会作用到后来的其他待选位置。
7. 所有读写由一把锁保护，支持续写途中加入第二条会话。
"""

from __future__ import annotations

import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np

from .model import MODEL, VOCAB_SIZE

MAX_LENGTH = 512

# 跨请求只暂存一个待选位置的前向结果。
CACHE_CAPACITY = 1

# 已确认待选位置的记忆长度，用于把“重复确认”与“未知位置”区分开。
RESOLVED_HISTORY = 128

CHOICE_PROMPT = "prompt"
CHOICE_SAMPLE = "sample"
CHOICE_MANUAL = "manual"
CONFIRM_MODES = (CHOICE_SAMPLE, CHOICE_MANUAL)


class StoreError(Exception):
    """存储层可预期的业务错误。"""


class PendingConflict(StoreError):
    """待选位置已确认/已过期，确认请求无效。"""


class ForwardUnavailable(StoreError):
    """重算前向失败；待选位置保持原样，可在原位置重试。"""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _new_pending_id() -> str:
    return f"pnd-{uuid.uuid4().hex[:12]}"


@dataclass
class PositionRecord:
    """单个已输出位置的留档。"""

    position: int
    kind: str                      # "prompt"（给定提示）或 "generated"（已选定输出）
    token: int                     # 该位置上的 token
    probs: np.ndarray              # 该位置做预测时的候选概率分布（和为 1）
    sample: float | None = None    # 抽样值 u in [0,1)，手动选择/提示位置为 None
    chosen: int | None = None      # 由 u 命中的 token；手动选择/提示位置为 None
    rule: str = CHOICE_PROMPT      # prompt / sample / manual
    top_prob: float | None = None  # 该位置候选分布中的最高概率
    threshold: float | None = None # 触发待选时生效的概率阈值
    cached_forward: bool | None = None  # 确认时是否直接用了缓存前向

    def to_json(self) -> dict:
        return {
            "position": self.position,
            "kind": self.kind,
            "token": int(self.token),
            "probs": [float(x) for x in self.probs],
            "sample": None if self.sample is None else float(self.sample),
            "chosen": None if self.chosen is None else int(self.chosen),
            "rule": self.rule,
            "top_prob": None if self.top_prob is None else float(self.top_prob),
            "threshold": None if self.threshold is None else float(self.threshold),
            "cached_forward": self.cached_forward,
        }


@dataclass
class ForwardResult:
    """一次单步前向的完整结果（可跨请求暂存的前向结果）。"""

    logits: np.ndarray
    probs: np.ndarray
    new_hidden: np.ndarray


@dataclass
class PendingStep:
    """一个停在待选状态的位置：只保留重放所需的状态，不保留完整前向。"""

    pending_id: str
    session_sid: str
    position: int
    input_token: int                # 进入这一步时的 token（会话的 last_token）
    hidden_before: np.ndarray       # 进入这一步前的隐状态 (H,)
    top_prob: float                 # 做阈值判定时的最高候选概率
    threshold: float                # 当时的阈值
    created_at: str = field(default_factory=_utc_now)
    view_count: int = 0
    reforward_count: int = 0        # 该位置累计重算次数（审计用）

    def summary_json(self, cached: bool) -> dict:
        return {
            "pending_id": self.pending_id,
            "sid": self.session_sid,
            "position": self.position,
            "input_token": int(self.input_token),
            "top_prob": float(self.top_prob),
            "threshold": float(self.threshold),
            "cached": bool(cached),
            "view_count": self.view_count,
            "reforward_count": self.reforward_count,
            "created_at": self.created_at,
        }


@dataclass
class Session:
    sid: str
    seed: int
    max_length: int
    prompt: list[int]
    threshold: float | None       # None 表示不设阈值，总是自动抽样
    rng: np.random.RandomState
    hidden: np.ndarray            # 下一步要用的隐状态；待选时保留“进入之前”的
    last_token: int               # 下一步要使用的输入 token
    next_position: int            # 下一个待产出位置的编号
    records: list[PositionRecord] = field(default_factory=list)
    pending: PendingStep | None = None
    created_at: str = field(default_factory=_utc_now)
    rounds: int = 0               # 参与合批前向的轮数

    @property
    def generated_count(self) -> int:
        return sum(1 for r in self.records if r.kind == "generated")

    @property
    def is_done(self) -> bool:
        return self.generated_count >= self.max_length

    @property
    def is_waiting(self) -> bool:
        return self.pending is not None

    @property
    def is_advanceable(self) -> bool:
        """是否应参与下一轮合批：未完成且没有停在待选状态。"""
        return not self.is_done and not self.is_waiting

    def tokens(self) -> list[int]:
        return [r.token for r in self.records]

    def summary(self) -> dict:
        return {
            "sid": self.sid,
            "seed": self.seed,
            "prompt": list(self.prompt),
            "threshold": self.threshold,
            "max_length": self.max_length,
            "generated": self.generated_count,
            "done": self.is_done,
            "waiting": self.is_waiting,
            "pending": None if self.pending is None else {
                "pending_id": self.pending.pending_id,
                "position": self.pending.position,
                "top_prob": float(self.pending.top_prob),
                "threshold": float(self.pending.threshold),
            },
            "next_position": self.next_position,
            "rounds": self.rounds,
            "tokens": self.tokens(),
            "created_at": self.created_at,
        }


def sample_token(probs: np.ndarray, rng: np.random.RandomState) -> tuple[float, int]:
    """
    按给定概率分布抽样一个 token。

    抽样值 u ~ Uniform[0,1)，再在累积分布上做 searchsorted 命中区间。
    返回 (u, chosen)，u 一并留档供网页回查“当时怎么抽中的”。

    手动选择路径不会调用这个函数，因此不消耗随机数。
    """
    u = float(rng.random_sample())
    cdf = np.cumsum(probs)
    chosen = int(np.searchsorted(cdf, u, side="left"))
    # 数值兜底：u 理论上严格小于 1，这里防止极端舍入导致越界。
    if chosen >= VOCAB_SIZE:
        chosen = VOCAB_SIZE - 1
    return u, chosen


def _validate_forward(logits: np.ndarray, probs: np.ndarray, hidden: np.ndarray) -> None:
    """重算路径的数值检查。"""
    if logits.shape != (VOCAB_SIZE,) or probs.shape != (VOCAB_SIZE,):
        raise ValueError("forward result shape mismatch")
    if hidden.shape != (hidden.size,) or hidden.ndim != 1:
        raise ValueError("forward hidden state is not a vector")
    if not np.all(np.isfinite(logits)) or not np.all(np.isfinite(probs)):
        raise ValueError("forward result contains non-finite values")
    if not np.isclose(float(probs.sum()), 1.0, atol=1e-9):
        raise ValueError("forward probabilities do not sum to 1")


class SessionStore:
    """进程内会话存储 + 合批续写引擎（线程安全）。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sessions: dict[str, Session] = {}
        self._order: list[str] = []
        # 全局观测：每轮合批前向的批量大小，便于自测/审计。
        self.batch_log: list[dict] = []
        # 跨请求前向缓存：最多 CACHE_CAPACITY 个待选位置，超出按创建顺序驱逐。
        self._forward_cache: OrderedDict[str, ForwardResult] = OrderedDict()
        # 已确认待选位置的留档（有界），用于识别重复确认。
        self._resolved: OrderedDict[str, dict] = OrderedDict()
        # 自测时可注入重算失败：值为还需触发的失败次数。
        self.forward_fail_remaining = 0

    # ------------------------------------------------------------------ #
    # 内部：前向缓存与重算
    # ------------------------------------------------------------------ #
    def _cache_forward(self, pending_id: str, result: ForwardResult) -> None:
        self._forward_cache[pending_id] = result
        self._forward_cache.move_to_end(pending_id)
        while len(self._forward_cache) > CACHE_CAPACITY:
            self._forward_cache.popitem(last=False)

    def _forward_for(
        self,
        step: PendingStep,
        force_recompute: bool = False,
    ) -> tuple[ForwardResult, bool]:
        """
        取得待选位置的前向结果。返回 (result, used_cache)。

        命中缓存则直接复用；否则按待选时保存的 (input_token, hidden_before)
        重算一次单条前向（批量大小为 1，与原先合批中的那一行运算完全一致）。
        重算成功也不写入缓存：缓存只保留“最近产生的待选位置”的那一份，
        保证跨请求最多暂存一个前向结果。强制重算会同时丢弃该位置的缓存，
        让后续确认也走重算路径。
        """
        if force_recompute:
            self._forward_cache.pop(step.pending_id, None)
        else:
            cached = self._forward_cache.get(step.pending_id)
            if cached is not None:
                return cached, True

        if self.forward_fail_remaining > 0:
            self.forward_fail_remaining -= 1
            raise ValueError("injected forward failure")

        tokens = np.asarray([step.input_token], dtype=np.int64)
        hidden = step.hidden_before[None, :].copy()
        logits, probs, new_hidden = MODEL.forward_batch(tokens, hidden)
        _validate_forward(logits[0], probs[0], new_hidden[0])
        step.reforward_count += 1
        return (
            ForwardResult(logits[0].copy(), probs[0].copy(), new_hidden[0].copy()),
            False,
        )

    def _find_pending(self, pending_id: str) -> tuple[Session, PendingStep]:
        for sid in self._order:
            session = self._sessions[sid]
            if session.pending is not None and session.pending.pending_id == pending_id:
                return session, session.pending
        # 已确认过的位置：重复/过期确认都按冲突处理。
        if pending_id in self._resolved:
            raise PendingConflict(
                "pending position was already confirmed; confirmation is stale"
            )
        # 形如待选编号但从没出现过：视为已过期；其他编号当作普通 404。
        if pending_id.startswith("pnd-"):
            raise PendingConflict("pending position does not exist or has expired")
        raise KeyError(pending_id)

    def _remember_resolved(self, pending_id: str, info: dict) -> None:
        self._resolved[pending_id] = info
        self._resolved.move_to_end(pending_id)
        while len(self._resolved) > RESOLVED_HISTORY:
            self._resolved.popitem(last=False)

    # ------------------------------------------------------------------ #
    # 会话管理
    # ------------------------------------------------------------------ #
    def create_session(
        self,
        prompt: list[int],
        seed: int,
        length: int,
        threshold: float | None = None,
    ) -> Session:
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
                threshold=threshold,
                rng=rng,
                hidden=hidden,
                last_token=prompt[-1],
                next_position=len(prompt),
            )
            for pos, (tok, probs) in enumerate(zip(prompt, prompt_probs)):
                session.records.append(
                    PositionRecord(
                        position=pos,
                        kind="prompt",
                        token=int(tok),
                        probs=probs,
                        rule=CHOICE_PROMPT,
                        top_prob=float(np.max(probs)),
                    )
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

    # ------------------------------------------------------------------ #
    # 回查
    # ------------------------------------------------------------------ #
    def inspect_position(self, sid: str, position: int) -> dict:
        with self._lock:
            if sid not in self._sessions:
                raise KeyError(sid)
            session = self._sessions[sid]
            if position < 0:
                raise ValueError("position must be >= 0")

            if session.pending is not None and position == session.pending.position:
                payload = session.pending.summary_json(
                    cached=session.pending.pending_id in self._forward_cache
                )
                payload["status"] = "waiting"
                payload["sid"] = sid
                payload["message"] = "该位置停在待选状态，请查看候选分布后确认。"
                return payload

            if position >= session.next_position:
                return {
                    "sid": sid,
                    "position": position,
                    "status": "pending",
                    "total_positions": session.next_position,
                }
            record = session.records[position]
            payload = record.to_json()
            payload["sid"] = sid
            payload["status"] = "ready"
            payload["total_positions"] = session.next_position
            return payload

    def list_pending(self) -> list[dict]:
        with self._lock:
            items = []
            for sid in self._order:
                step = self._sessions[sid].pending
                if step is not None:
                    items.append(
                        step.summary_json(cached=step.pending_id in self._forward_cache)
                    )
            return items

    def inspect_pending(self, pending_id: str, force_recompute: bool = False) -> dict:
        """
        查看某个待选位置的候选分布。

        命中缓存时不重算；否则重算一次前向。重算失败抛出 ForwardUnavailable，
        待选位置原样保留，可稍后在原位置重试。``force_recompute=True`` 时
        丢弃该位置的缓存、强制重算，后续确认也因此会重算。
        """
        with self._lock:
            session, step = self._find_pending(pending_id)
            step.view_count += 1
            try:
                result, used_cache = self._forward_for(
                    step, force_recompute=force_recompute
                )
            except ValueError as err:
                raise ForwardUnavailable(str(err)) from err

            payload = step.summary_json(cached=step.pending_id in self._forward_cache)
            payload["sid"] = session.sid
            payload["status"] = "waiting"
            payload["probs"] = [float(x) for x in result.probs]
            payload["recomputed"] = not used_cache
            payload["used_cache"] = used_cache
            # 重算失败时也把“这次没算成”如实标出来，页面可据此提示。
            payload["error"] = None
            return payload

    def resolve_pending(
        self,
        pending_id: str,
        mode: str,
        token: int | None = None,
    ) -> dict:
        """
        确认一个待选位置。

        mode="manual"：使用给定 token，不消耗随机数；
        mode="sample"：按原规则从该位置的概率分布抽样，消耗一个随机数。

        确认只作用于 ``pending_id`` 指明的那个待选位置。该位置已被确认过
        （重复确认）或不存在/已过期时抛出 PendingConflict。再次确认不会
        作用到同会话后来的其他待选位置。
        """
        with self._lock:
            session, step = self._find_pending(pending_id)

            if mode not in CONFIRM_MODES:
                raise ValueError("mode must be 'manual' or 'sample'")
            if mode == CHOICE_MANUAL:
                if token is None:
                    raise ValueError("manual mode requires token")
                if isinstance(token, bool) or not isinstance(token, int):
                    raise ValueError("token must be an integer")
                if not 0 <= token < VOCAB_SIZE:
                    raise ValueError(f"token out of range [0, {VOCAB_SIZE - 1}]")
            else:
                if token is not None:
                    raise ValueError("sample mode does not accept token")

            try:
                result, used_cache = self._forward_for(step)
            except ValueError as err:
                raise ForwardUnavailable(str(err)) from err

            if mode == CHOICE_MANUAL:
                chosen = int(token)
                u = None
                record_rule = CHOICE_MANUAL
            else:
                u, chosen = sample_token(result.probs, session.rng)
                record_rule = CHOICE_SAMPLE

            record = PositionRecord(
                position=step.position,
                kind="generated",
                token=chosen,
                probs=result.probs.copy(),
                sample=u,
                chosen=(chosen if record_rule == CHOICE_SAMPLE else None),
                rule=record_rule,
                top_prob=step.top_prob,
                threshold=step.threshold,
                cached_forward=used_cache,
            )
            session.records.append(record)
            session.hidden = result.new_hidden.copy()
            session.last_token = chosen
            session.next_position += 1
            session.pending = None
            self._forward_cache.pop(pending_id, None)

            payload = {
                "pending_id": pending_id,
                "sid": session.sid,
                "position": step.position,
                "mode": record_rule,
                "record": record.to_json(),
                "used_cache": used_cache,
                "recomputed": not used_cache,
                "session": session.summary(),
            }
            self._remember_resolved(
                pending_id,
                {
                    "sid": session.sid,
                    "position": step.position,
                    "token": chosen,
                    "rule": record_rule,
                    "at": _utc_now(),
                },
            )
            return payload

    # ------------------------------------------------------------------ #
    # 逐轮合批推进
    # ------------------------------------------------------------------ #
    def advance(self) -> dict:
        """
        推进一轮：所有未完成且不在待选的会话各处理一个 token。

        整轮只做一次合批前向（MODEL.forward_batch）。停在待选的会话跳过本轮，
        不参与合批；其余未完成会话仍按每轮一次合批前向推进。
        """
        with self._lock:
            active = [
                self._sessions[sid]
                for sid in self._order
                if self._sessions[sid].is_advanceable
            ]
            skipped = [
                sid
                for sid in self._order
                if self._sessions[sid].is_waiting
            ]
            if not active:
                return {
                    "advanced": 0,
                    "batch_size": 0,
                    "sessions": [],
                    "forwarded": [],
                    "pending": [],
                    "skipped_waiting": skipped,
                    "message": "no advanceable session",
                }

            # 待选位置记录的是“进入这一步之前”的隐状态。重算前向时总是按
            # 待选位置自己保存的状态计算，因此不受会话后续推进影响；
            # 缓存只在待选位置刚产生时写入，也只服务于那个位置。
            # 已完成的会话不参与（is_advanceable 已排除 done/waiting）。
            tokens = np.asarray([s.last_token for s in active], dtype=np.int64)
            hidden = np.stack([s.hidden for s in active])

            # —— 本轮唯一一次模型前向（合批） ——
            logits, probs, new_hidden = MODEL.forward_batch(tokens, hidden)

            advanced_sids = []
            forwarded_sids = []
            pending_created = []
            for i, session in enumerate(active):
                forwarded_sids.append(session.sid)
                session.rounds += 1
                row_probs = probs[i]
                top_prob = float(np.max(row_probs))

                # 阈值判定：最高候选概率严格低于阈值 → 停在待选状态。
                # 显式保留并回滚会话状态（隐状态、输入 token、位置都回到
                # 进入本步之前），保证“停在待选”时的进度与多轮合批混跑下
                # 完全一致；随机数流没有被碰过，自然保持原进度。
                if session.threshold is not None and top_prob < session.threshold:
                    step = PendingStep(
                        pending_id=_new_pending_id(),
                        session_sid=session.sid,
                        position=session.next_position,
                        input_token=int(tokens[i]),
                        hidden_before=np.copy(hidden[i]),
                        top_prob=top_prob,
                        threshold=float(session.threshold),
                    )
                    session.pending = step
                    session.hidden = np.copy(hidden[i])
                    session.last_token = int(tokens[i])
                    # 把本步的完整前向结果放进跨请求缓存（容量 1，自动驱逐旧的）。
                    self._cache_forward(
                        step.pending_id,
                        ForwardResult(
                            logits=np.copy(logits[i]),
                            probs=np.copy(row_probs),
                            new_hidden=np.copy(new_hidden[i]),
                        ),
                    )
                    pending_created.append(step)
                    continue

                u, chosen = sample_token(row_probs, session.rng)
                session.records.append(
                    PositionRecord(
                        position=session.next_position,
                        kind="generated",
                        token=chosen,
                        probs=np.copy(row_probs),
                        sample=u,
                        chosen=chosen,
                        rule=CHOICE_SAMPLE,
                        top_prob=top_prob,
                        threshold=None,
                        cached_forward=None,
                    )
                )
                session.hidden = np.copy(new_hidden[i])
                session.last_token = chosen
                session.next_position += 1
                advanced_sids.append(session.sid)

            self.batch_log.append(
                {
                    "round": len(self.batch_log),
                    "batch_size": len(active),
                    "sessions": list(forwarded_sids),
                    "advanced": list(advanced_sids),
                    "pending": [p.pending_id for p in pending_created],
                    "skipped_waiting": list(skipped),
                    "at": _utc_now(),
                }
            )
            return {
                "advanced": len(advanced_sids),
                "batch_size": len(active),
                "sessions": advanced_sids,
                "forwarded": forwarded_sids,
                "pending": [
                    p.summary_json(cached=p.pending_id in self._forward_cache)
                    for p in pending_created
                ],
                "skipped_waiting": skipped,
            }

    # ------------------------------------------------------------------ #
    # 测试辅助
    # ------------------------------------------------------------------ #
    def reset(self) -> None:
        """清空全部状态（自测用）。"""
        with self._lock:
            self._sessions.clear()
            self._order.clear()
            self.batch_log.clear()
            self._forward_cache.clear()
            self._resolved.clear()
            self.forward_fail_remaining = 0


# 进程级单例存储。
STORE = SessionStore()
