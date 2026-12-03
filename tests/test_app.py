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
"""

from __future__ import annotations

import unittest

import numpy as np

from app.model import MODEL, VOCAB_SIZE, TinyRNNLM
from app.store import SessionStore, sample_token


def _gen_records(store: SessionStore, sid: str) -> list[dict]:
    session = store.get(sid)
    return [r.to_json() for r in session.records if r.kind == "generated"]


def _all_records(store: SessionStore, sid: str) -> list[dict]:
    return [r.to_json() for r in store.get(sid).records]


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


if __name__ == "__main__":
    unittest.main(verbosity=2)
