# -*- coding: utf-8 -*-
"""
自测脚本（标准库 unittest，无需额外依赖）。

覆盖需求：
  1. 固定权重确定性：同一进程/不同进程构造的模型权重一致。
  2. 合批前向与批量大小为 1 时逐位一致（单跑/混跑数值一致的根保证）。
  3. 同提示 + 同种子：单跑与混跑，每个位置的概率分布、抽样值 u、选中 token 完全一致。
  4. 续写途中加入第二条会话：先跑者的历史轨迹不被改变，新会话与它自己单跑一致；
     每轮只发生一次合批前向（批量大小随会话数变化）。
  5. 回查：已输出位置可查全量候选概率/抽样值/选中 token，未输出位置为 pending。
  6. Flask HTTP API 端到端冒烟。
  7. 概率阈值：最高候选概率低于阈值时停在待选，保留输出与随机数进度；
     手选不消耗随机数，位置回查标明选择方式，后续从实际选出的 token 继续。
  8. 两个断点并存；跨请求最多暂存一个前向结果，全部待选位置仍可查看/确认。
  9. 确认只作用于当时看到的待选位置；重复/过期确认返回冲突。
 10. 重算前向失败后待选位置保持原样，可在原位置重试。
"""

from __future__ import annotations

import unittest

import numpy as np

from app.model import MODEL, VOCAB_SIZE, TinyRNNLM
from app.store import (
    PendingConflict,
    SessionStore,
    StoreError,
    ForwardUnavailable,
    sample_token,
)


def _gen_records(store: SessionStore, sid: str) -> list[dict]:
    session = store.get(sid)
    return [r.to_json() for r in session.records if r.kind == "generated"]


def _all_records(store: SessionStore, sid: str) -> list[dict]:
    return [r.to_json() for r in store.get(sid).records]


def _rng_equal(a, b) -> bool:
    return all(
        np.array_equal(x, y) if isinstance(x, np.ndarray) else x == y
        for x, y in zip(a, b)
    )


class ModelDeterminismTests(unittest.TestCase):
    def test_weights_are_fixed_and_frozen(self):
        other = TinyRNNLM()
        for name in ("embed", "w_x", "w_h", "b_h", "v", "b_v"):
            np.testing.assert_array_equal(
                getattr(MODEL, name), getattr(other, name), err_msg=f"weight {name} not deterministic"
            )
            self.assertFalse(getattr(MODEL, name).flags.writeable, f"{name} must be frozen")

    def test_softmax_rows_are_distributions(self):
        rng = np.random.RandomState(0)
        tokens = rng.randint(0, VOCAB_SIZE, size=4)
        hidden = rng.normal(size=(4, MODEL.w_h.shape[0]))
        _, probs, _ = MODEL.forward_batch(tokens, hidden)
        np.testing.assert_allclose(probs.sum(axis=1), np.ones(4), atol=1e-12)
        self.assertTrue((probs >= 0).all())

    def test_batch_size_independent_numerics(self):
        """同样的 (token, hidden)，放在 B=1 与 B=4 里结果必须逐位相同。"""
        rng = np.random.RandomState(7)
        tokens = rng.randint(0, VOCAB_SIZE, size=4)
        hidden = rng.normal(size=(4, MODEL.w_h.shape[0]))

        logits_b, probs_b, newh_b = MODEL.forward_batch(tokens, hidden)
        for i in range(4):
            logits_1, probs_1, newh_1 = MODEL.forward_batch(tokens[i:i + 1], hidden[i:i + 1])
            np.testing.assert_array_equal(logits_b[i], logits_1[0], "logits differ by batch size")
            np.testing.assert_array_equal(probs_b[i], probs_1[0], "probs differ by batch size")
            np.testing.assert_array_equal(newh_b[i], newh_1[0], "hidden differ by batch size")


class SamplingConsistencyTests(unittest.TestCase):
    def setUp(self):
        # 每个用例独立存储，互不污染。
        self.store = SessionStore()
        self.prompt = [3, 7, 11]
        self.seed = 42
        self.length = 8

    def test_same_seed_single_and_mixed_match_every_position(self):
        # A：单跑，一口气推进 length 轮。
        store_a = SessionStore()
        sid_a = store_a.create_session(self.prompt, self.seed, self.length)["sid"] if False else \
            store_a.create_session(self.prompt, self.seed, self.length).sid
        for _ in range(self.length):
            store_a.advance()

        # B：与另一条不同种子的会话混跑，同样 length 轮。
        store_b = SessionStore()
        sid_b1 = store_b.create_session(self.prompt, self.seed, self.length).sid
        sid_b2 = store_b.create_session([1, 2, 3], self.seed + 999, self.length).sid
        for _ in range(self.length):
            result = store_b.advance()
            self.assertEqual(result["batch_size"], 2)

        rec_a = _all_records(store_a, sid_a)
        rec_b = _all_records(store_b, sid_b1)
        self.assertEqual(len(rec_a), len(rec_b))
        for pos, (ra, rb) in enumerate(zip(rec_a, rec_b)):
            self.assertEqual(ra["kind"], rb["kind"])
            self.assertEqual(ra["token"], rb["token"], f"token mismatch at {pos}")
            np.testing.assert_array_equal(
                np.asarray(ra["probs"]), np.asarray(rb["probs"]),
                err_msg=f"probs mismatch at {pos}",
            )
            self.assertEqual(ra["sample"], rb["sample"], f"sample u mismatch at {pos}")
            self.assertEqual(ra["chosen"], rb["chosen"], f"chosen mismatch at {pos}")

        # 混跑中的另一条会话也要与它自己单独跑一致。
        store_c = SessionStore()
        sid_c = store_c.create_session([1, 2, 3], self.seed + 999, self.length).sid
        for _ in range(self.length):
            store_c.advance()
        for rc1, rc2 in zip(_all_records(store_b, sid_b2), _all_records(store_c, sid_c)):
            self.assertEqual(rc1["token"], rc2["token"])
            self.assertEqual(rc1["sample"], rc2["sample"])
            np.testing.assert_array_equal(np.asarray(rc1["probs"]), np.asarray(rc2["probs"]))

    def test_midway_join_keeps_history_and_one_forward_per_round(self):
        store = SessionStore()
        first = store.create_session(self.prompt, self.seed, self.length).sid

        call_log = []
        original_forward = type(MODEL).forward_batch

        def counting_forward(self_model, tokens, hidden):
            call_log.append(int(tokens.shape[0]))
            return original_forward(self_model, tokens, hidden)

        type(MODEL).forward_batch = counting_forward
        try:
            # 前 3 轮只有第一条会话：批量大小必须恒为 1。
            for _ in range(3):
                store.advance()
            self.assertEqual(call_log[-3:], [1, 1, 1])

            # 途中加入第二条会话。
            second = store.create_session([9, 0], self.seed + 7, self.length).sid
            joined_at_calls = len(call_log)

            # 再推进 5 轮：每轮批量大小必须为 2，且每轮只有一次前向。
            for _ in range(5):
                store.advance()
            self.assertEqual(call_log[joined_at_calls:], [2, 2, 2, 2, 2])
        finally:
            type(MODEL).forward_batch = original_forward

        # 第一条会话前 3 个生成位置必须与“全程单跑”的前 3 个完全一致。
        ref = SessionStore()
        ref_sid = ref.create_session(self.prompt, self.seed, self.length).sid
        for _ in range(3):
            ref.advance()
        ref_gen = _gen_records(ref, ref_sid)
        first_gen = _gen_records(store, first)
        self.assertEqual(len(first_gen), 8)
        for ra, rb in zip(ref_gen, first_gen[:3]):
            self.assertEqual(ra["token"], rb["token"])
            self.assertEqual(ra["sample"], rb["sample"])
            np.testing.assert_array_equal(np.asarray(ra["probs"]), np.asarray(rb["probs"]))

        # 第二条会话的 5 个位置必须与它自己单跑的前 5 个完全一致。
        ref2 = SessionStore()
        ref2_sid = ref2.create_session([9, 0], self.seed + 7, self.length).sid
        for _ in range(5):
            ref2.advance()
        for ra, rb in zip(_gen_records(ref2, ref2_sid), _gen_records(store, second)[:5]):
            self.assertEqual(ra["token"], rb["token"])
            self.assertEqual(ra["sample"], rb["sample"])
            np.testing.assert_array_equal(np.asarray(ra["probs"]), np.asarray(rb["probs"]))

    def test_inspect_ready_and_pending_positions(self):
        store = SessionStore()
        sid = store.create_session(self.prompt, self.seed, self.length).sid
        # 还没生成时：提示位置可查，续写位置全部 pending。
        ready = store.inspect_position(sid, 0)
        self.assertEqual(ready["status"], "ready")
        self.assertEqual(ready["kind"], "prompt")
        self.assertEqual(len(ready["probs"]), VOCAB_SIZE)
        self.assertIsNone(ready["sample"])

        pending = store.inspect_position(sid, len(self.prompt))
        self.assertEqual(pending["status"], "pending")

        store.advance()
        gen_pos = len(self.prompt)
        info = store.inspect_position(sid, gen_pos)
        self.assertEqual(info["status"], "ready")
        self.assertEqual(info["kind"], "generated")
        self.assertIsNotNone(info["sample"])
        self.assertTrue(0.0 <= info["sample"] < 1.0)
        self.assertEqual(info["chosen"], info["token"])
        # 概率质量守恒。
        self.assertAlmostEqual(sum(info["probs"]), 1.0, places=12)

        # 抽样值确实按 CDF 命中：手工复算 chosen。
        cdf = np.cumsum(np.asarray(info["probs"]))
        expected = int(np.searchsorted(cdf, info["sample"], side="left"))
        expected = min(expected, VOCAB_SIZE - 1)
        self.assertEqual(expected, info["chosen"])

        with self.assertRaises(KeyError):
            store.inspect_position("deadbeef", 0)
        with self.assertRaises(ValueError):
            store.inspect_position(sid, -1)

    def test_sample_token_distribution_matches_probs(self):
        probs = np.full(VOCAB_SIZE, 1.0 / VOCAB_SIZE)
        rng = np.random.RandomState(123)
        counts = np.zeros(VOCAB_SIZE, dtype=int)
        n = 12000
        for _ in range(n):
            _, chosen = sample_token(probs, rng)
            counts[chosen] += 1
        # 均匀分布下频率应接近 1/V（宽松界，防 flake）。
        np.testing.assert_allclose(counts / n, probs, atol=0.03)


class ApiSmokeTests(unittest.TestCase):
    def setUp(self):
        from app import app
        self.client = app.test_client()

    def test_http_flow(self):
        resp = self.client.get("/healthz")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.get_json()["status"], "ok")

        created = self.client.post(
            "/api/sessions",
            json={"prompt": [3, 7, 11], "seed": 42, "length": 3},
        )
        self.assertEqual(created.status_code, 201)
        sid = created.get_json()["sid"]

        # 参数校验。
        bad = self.client.post("/api/sessions", json={"prompt": [], "seed": 1, "length": 3})
        self.assertEqual(bad.status_code, 400)
        bad2 = self.client.post("/api/sessions", json={"prompt": [999], "seed": 1, "length": 3})
        self.assertEqual(bad2.status_code, 400)

        for step in range(3):
            adv = self.client.post("/api/advance", json={})
            self.assertEqual(adv.status_code, 200)
            self.assertEqual(adv.get_json()["batch_size"], 1)

        detail = self.client.get(f"/api/sessions/{sid}")
        self.assertEqual(detail.status_code, 200)
        body = detail.get_json()
        # 3 个提示 + 3 个生成。
        self.assertEqual(len(body["positions"]), 6)
        self.assertTrue(all(p["kind"] == "prompt" for p in body["positions"][:3]))
        self.assertTrue(all(p["kind"] == "generated" for p in body["positions"][3:]))

        pending = self.client.get(f"/api/sessions/{sid}/positions/6")
        self.assertEqual(pending.get_json()["status"], "pending")
        missing = self.client.get("/api/sessions/nope/positions/0")
        self.assertEqual(missing.status_code, 404)

        batches = self.client.get("/api/batches")
        self.assertEqual(len(batches.get_json()["batches"]), 3)
        self.assertTrue(all(b["batch_size"] == 1 for b in batches.get_json()["batches"]))


class ThresholdPendingTests(unittest.TestCase):
    """概率阈值触发的待选状态。"""

    def setUp(self):
        # 阈值 0.16 时，下面两条会话在位置 3 都会待选（最高概率约 0.14–0.15）。
        self.store = SessionStore()

    def _two_waiting(self) -> tuple[str, str]:
        a = self.store.create_session([3, 7, 11], 42, 4, threshold=0.16).sid
        b = self.store.create_session([1, 2, 3], 42, 4, threshold=0.16).sid
        result = self.store.advance()
        self.assertEqual(result["batch_size"], 2)
        self.assertEqual(result["advanced"], 0)
        self.assertEqual(len(result["pending"]), 2)
        return a, b

    def test_pause_keeps_state_and_rng_and_skips_batching(self):
        a, _ = self._two_waiting()
        session = self.store.get(a)
        # 停在进入这一步之前：位置、最后 token、隐状态与随机数进度都没变。
        self.assertEqual(session.next_position, 3)
        self.assertEqual(session.last_token, 11)
        self.assertEqual(len(session.records), 3)
        self.assertTrue(session.is_waiting)

        rng_before = session.rng.get_state()

        # 两条都在待选：本轮没有可合批的会话，被跳过而不是空转前向。
        result = self.store.advance()
        self.assertEqual(result["batch_size"], 0)
        self.assertEqual(result["advanced"], 0)
        self.assertEqual(sorted(result["skipped_waiting"]), sorted([a, self.store.list_sessions()[1].sid]))
        self.assertTrue(_rng_equal(rng_before, session.rng.get_state()))

    def test_manual_choice_does_not_consume_rng_and_marks_rule(self):
        a, _ = self._two_waiting()
        session = self.store.get(a)
        step = session.pending
        rng_before = session.rng.get_state()
        token = 5

        result = self.store.resolve_pending(step.pending_id, "manual", token)
        self.assertEqual(result["record"]["rule"], "manual")
        self.assertEqual(result["record"]["token"], token)
        self.assertIsNone(result["record"]["sample"])
        self.assertIsNone(result["record"]["chosen"])
        self.assertEqual(result["session"]["generated"], 1)
        # 手选不消耗随机数。
        self.assertTrue(_rng_equal(rng_before, session.rng.get_state()))
        # 位置回查标明选择方式，后续从实际选出的 token 继续。
        info = self.store.inspect_position(a, 3)
        self.assertEqual(info["status"], "ready")
        self.assertEqual(info["rule"], "manual")
        self.assertEqual(info["token"], token)
        self.assertEqual(session.last_token, token)
        self.assertEqual(session.next_position, 4)

    def test_sample_choice_matches_uninterrupted_run(self):
        """阈值待选后“按原规则抽样确认”，轨迹应与不设阈值一口气跑完逐位一致。"""
        length = 6
        gated = SessionStore()
        sid = gated.create_session([3, 7, 11], 42, length, threshold=0.16).sid
        for _ in range(20):
            if gated.get(sid).is_done:
                break
            result = gated.advance()
            for step in result["pending"]:
                gated.resolve_pending(step["pending_id"], "sample")
        self.assertTrue(gated.get(sid).is_done)

        ref = SessionStore()
        ref_sid = ref.create_session([3, 7, 11], 42, length).sid
        for _ in range(length):
            ref.advance()

        a = [r for r in _all_records(gated, sid) if r["kind"] == "generated"]
        b = [r for r in _all_records(ref, ref_sid) if r["kind"] == "generated"]
        self.assertEqual(len(a), len(b))
        for ra, rb in zip(a, b):
            self.assertEqual(ra["token"], rb["token"])
            self.assertEqual(ra["sample"], rb["sample"])
            self.assertEqual(ra["rule"], "sample")
            np.testing.assert_array_equal(np.asarray(ra["probs"]), np.asarray(rb["probs"]))

    def test_both_pendings_visible_only_one_cached_forward(self):
        a, b = self._two_waiting()
        items = self.store.list_pending()
        self.assertEqual(len(items), 2)
        # 跨请求最多暂存一个前向结果。
        self.assertEqual(sum(1 for x in items if x["cached"]), 1)
        # 全部待选位置仍可查看：一个命中缓存，另一个按当时状态重算。
        seen_cache = set()
        for item in items:
            info = self.store.inspect_pending(item["pending_id"])
            self.assertEqual(len(info["probs"]), VOCAB_SIZE)
            self.assertAlmostEqual(sum(info["probs"]), 1.0, places=12)
            seen_cache.add(info["used_cache"])
            self.assertLessEqual(info["top_prob"], item["threshold"])
        self.assertEqual(seen_cache, {True, False})
        # 缓存里的那个确认时不需要重算；另一个确认时会重算，但结果一致。
        for item in items:
            if item["cached"]:
                res = self.store.resolve_pending(item["pending_id"], "manual", 1)
                self.assertTrue(res["used_cache"])
                self.assertFalse(res["recomputed"])
            else:
                res = self.store.resolve_pending(item["pending_id"], "manual", 2)
                self.assertFalse(res["used_cache"])
                self.assertTrue(res["recomputed"])
                self.assertGreaterEqual(res["record"]["probs"][0], 0.0)
        # 两条断点都解决后，下一轮重新合批。
        result = self.store.advance()
        self.assertEqual(result["batch_size"], 2)
        self.assertEqual(result["skipped_waiting"], [])

    def test_confirm_binds_to_seen_position_and_conflicts(self):
        a, _ = self._two_waiting()
        session = self.store.get(a)
        first = session.pending.pending_id
        self.store.resolve_pending(first, "manual", 3)

        # 同会话后来的待选位置：确认第一次的 pid 不能作用到它。
        self.store.advance()
        second_step = self.store.get(a).pending
        self.assertIsNotNone(second_step, "阈值应让同会话的新位置再次待选")
        with self.assertRaises(PendingConflict):
            self.store.resolve_pending(first, "manual", 7)
        self.assertEqual(self.store.get(a).pending.pending_id, second_step.pending_id)
        self.assertNotEqual(second_step.pending_id, first)

        # 确认第二个后可继续推进。
        self.store.resolve_pending(second_step.pending_id, "sample")
        # 已确认位置的重复确认 → 冲突（即使此时可能已出现新的待选位置）。
        with self.assertRaises(PendingConflict):
            self.store.resolve_pending(second_step.pending_id, "sample")
        # 形如待选编号但从未存在过的 pid 也按过期处理。
        with self.assertRaises(PendingConflict):
            self.store.resolve_pending("pnd-000000000000", "manual", 0)
        # 格式不符的未知 pid 仍按 404 处理。
        with self.assertRaises(KeyError):
            self.store.resolve_pending("nope", "manual", 0)

    def test_validation_and_non_gated_sessions(self):
        # 阈值合并到会话外：超过阈值的会话照常抽样，不受影响。
        store = SessionStore()
        a = store.create_session([3, 7, 11], 42, 2).sid
        b = store.create_session([1, 2, 3], 42, 2, threshold=0.14).sid
        result = store.advance()
        self.assertEqual(result["batch_size"], 2)
        self.assertEqual(result["advanced"], 1)
        self.assertEqual(len(result["pending"]), 1)
        self.assertEqual(store.get(a).records[-1].rule, "sample")
        self.assertTrue(store.get(b).is_waiting)

        # 参数校验：手选越界、sample 模式带 token、非法 mode 都不改变状态。
        pid = store.get(b).pending.pending_id
        for kwargs in (
            {"mode": "manual", "token": VOCAB_SIZE},
            {"mode": "manual", "token": -1},
            {"mode": "manual"},
            {"mode": "sample", "token": 1},
            {"mode": "bogus"},
        ):
            with self.assertRaises(ValueError):
                store.resolve_pending(pid, **kwargs)
        self.assertEqual(store.get(b).pending.pending_id, pid)

    def test_reforward_failure_keeps_pending_and_retries(self):
        a, _ = self._two_waiting()
        # a 的待选位置没有缓存（缓存被后一条会话占用）。
        items = self.store.list_pending()
        target = next(x for x in items if x["sid"] == a)
        self.assertFalse(target["cached"])
        pid = target["pending_id"]

        self.store.forward_fail_remaining = 1
        with self.assertRaises(ForwardUnavailable):
            self.store.inspect_pending(pid)
        # 待选位置原样保留，可查看。
        self.assertIsNotNone(self.store.get(a).pending)
        self.assertEqual(self.store.get(a).pending.pending_id, pid)

        # 在原位置重试查看：成功。
        info = self.store.inspect_pending(pid)
        self.assertTrue(info["recomputed"])
        self.assertEqual(info["reforward_count"], 1)

        # 确认时重算失败：没消耗随机数、没写记录、位置仍待选。
        rng_before = self.store.get(a).rng.get_state()
        before_positions = self.store.get(a).next_position
        self.store.forward_fail_remaining = 1
        with self.assertRaises(ForwardUnavailable):
            self.store.resolve_pending(pid, "sample")
        self.assertTrue(_rng_equal(rng_before, self.store.get(a).rng.get_state()))
        self.assertEqual(self.store.get(a).next_position, before_positions)
        self.assertEqual(self.store.get(a).pending.pending_id, pid)

        # 原位置重试确认：成功，后续从选出的 token 继续。
        res = self.store.resolve_pending(pid, "sample")
        self.assertEqual(res["record"]["rule"], "sample")
        self.assertEqual(res["session"]["next_position"], before_positions + 1)
        self.assertEqual(self.store.get(a).last_token, res["record"]["token"])


class ThresholdApiTests(unittest.TestCase):
    def setUp(self):
        from app import app
        from app.store import STORE

        STORE.reset()
        app.config["TESTING"] = True
        self.client = app.test_client()

    def test_http_threshold_flow_and_conflicts(self):
        resp = self.client.post(
            "/api/sessions",
            json={"prompt": [3, 7, 11], "seed": 42, "length": 3, "threshold": 0.16},
        )
        self.assertEqual(resp.status_code, 201)
        self.assertEqual(resp.get_json()["threshold"], 0.16)

        # 阈值参数校验。
        bad = self.client.post(
            "/api/sessions",
            json={"prompt": [1], "seed": 1, "length": 2, "threshold": 1.5},
        )
        self.assertEqual(bad.status_code, 400)
        bad2 = self.client.post(
            "/api/sessions",
            json={"prompt": [1], "seed": 1, "length": 2, "threshold": "x"},
        )
        self.assertEqual(bad2.status_code, 400)

        adv = self.client.post("/api/advance", json={})
        body = adv.get_json()
        self.assertEqual(body["batch_size"], 1)
        self.assertEqual(body["advanced"], 0)
        pid = body["pending"][0]["pending_id"]

        waiting = self.client.get("/api/sessions/{0}/positions/3".format(resp.get_json()["sid"]))
        self.assertEqual(waiting.get_json()["status"], "waiting")

        view = self.client.get(f"/api/pending/{pid}")
        self.assertEqual(view.status_code, 200)
        data = view.get_json()
        self.assertTrue(data["used_cache"])
        self.assertFalse(data["recomputed"])

        manual = self.client.post(
            f"/api/pending/{pid}/resolve", json={"mode": "manual", "token": 4}
        )
        self.assertEqual(manual.status_code, 200)
        rec = manual.get_json()["record"]
        self.assertEqual((rec["rule"], rec["token"]), ("manual", 4))

        # 重复确认 → 409。
        again = self.client.post(
            f"/api/pending/{pid}/resolve", json={"mode": "sample"}
        )
        self.assertEqual(again.status_code, 409)
        self.assertEqual(again.get_json()["status"], "conflict")

        # 不存在的待选编号 → 409（过期）。
        expired = self.client.post(
            "/api/pending/pnd-000000000000/resolve", json={"mode": "manual", "token": 0}
        )
        self.assertEqual(expired.status_code, 409)

    def test_http_forward_failure_recovery(self):
        resp = self.client.post(
            "/api/sessions",
            json={"prompt": [3, 7, 11], "seed": 42, "length": 3, "threshold": 0.16},
        )
        sid = resp.get_json()["sid"]
        self.client.post("/api/advance", json={})
        from app.store import STORE

        pid = STORE.list_pending()[0]["pending_id"]

        # 测试开关未开时不可注入故障。
        blocked = self.client.post("/api/_test/forward-fail", json={"count": 1})
        self.assertEqual(blocked.status_code, 403)

        # 缓存被强制丢掉后，查看改用重算路径；注入失败 → 503，位置保留。
        STORE.forward_fail_remaining = 1
        failed = self.client.get(f"/api/pending/{pid}?recompute=1")
        self.assertEqual(failed.status_code, 503)
        self.assertTrue(failed.get_json()["retryable"])
        still = self.client.get(f"/api/sessions/{sid}")
        self.assertEqual(still.get_json()["pending"]["pending_id"], pid)

        # 原位置重试成功（强制重算，因此确实重算了前向）。
        ok = self.client.get(f"/api/pending/{pid}?recompute=1")
        self.assertEqual(ok.status_code, 200)
        self.assertTrue(ok.get_json()["recomputed"])

        # 强制重算会丢弃缓存；确认时的重算失败 → 503，仍待选；重试后成功。
        stale = self.client.get(f"/api/pending/{pid}?recompute=1")
        self.assertEqual(stale.status_code, 200)
        STORE.forward_fail_remaining = 1
        failed2 = self.client.post(
            f"/api/pending/{pid}/resolve", json={"mode": "manual", "token": 2}
        )
        self.assertEqual(failed2.status_code, 503)
        self.assertEqual(self.client.get(f"/api/sessions/{sid}").get_json()["pending"]["pending_id"], pid)
        ok2 = self.client.post(f"/api/pending/{pid}/resolve", json={"mode": "manual", "token": 2})
        self.assertEqual(ok2.status_code, 200)
        self.assertTrue(ok2.get_json()["recomputed"])
        STORE.reset()

    def test_http_index_and_pages(self):
        page = self.client.get("/")
        self.assertEqual(page.status_code, 200)
        html = page.get_data(as_text=True)
        self.assertIn("概率阈值", html)
        self.assertIn("待选位置", html)


if __name__ == "__main__":
    unittest.main(verbosity=2)
