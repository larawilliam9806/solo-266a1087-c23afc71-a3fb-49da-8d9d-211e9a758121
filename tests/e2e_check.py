# -*- coding: utf-8 -*-
"""端到端 HTTP 验证脚本：单跑 vs 混跑一致性、中途加入、位置回查。"""
import json
import urllib.request

BASE = "http://127.0.0.1:8000"


def call(method, path, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(
        BASE + path, data=data, method=method,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read())


def gen_trace(prompt, seed, length, mixed_with=None):
    """建会话并推进 length 轮，返回生成位置的 (token, sample, probs) 列表。"""
    sid = call("POST", "/api/sessions",
               {"prompt": prompt, "seed": seed, "length": length})["sid"]
    if mixed_with is not None:
        call("POST", "/api/sessions",
             {"prompt": mixed_with[0], "seed": mixed_with[1], "length": length})
    for _ in range(length):
        call("POST", "/api/advance", {})
    detail = call("GET", f"/api/sessions/{sid}")
    gens = [p for p in detail["positions"] if p["kind"] == "generated"]
    return sid, [(p["token"], p["sample"], p["probs"]) for p in gens]


# 注意：服务端 STORE 是共享单例，下面两组用不同 seed 区分，但每条会话内部轨迹独立。
print("== 1. 单跑 A：prompt=[3,7,11] seed=42 length=6 ==")
sid_a, trace_a = gen_trace([3, 7, 11], 42, 6)
for i, (tok, u, _) in enumerate(trace_a):
    print(f"  pos {3+i}: token={tok:2d}  u={u:.10f}")

print("== 2. 混跑 B：同 prompt/seed，与另一会话合批 ==")
sid_b, trace_b = gen_trace([3, 7, 11], 42, 6, mixed_with=([1, 2, 3], 1041))
for i, (tok, u, _) in enumerate(trace_b):
    print(f"  pos {3+i}: token={tok:2d}  u={u:.10f}")

assert len(trace_a) == len(trace_b) == 6
for i, (a, b) in enumerate(zip(trace_a, trace_b)):
    assert a[0] == b[0], f"token mismatch @{i}"
    assert a[1] == b[1], f"sample mismatch @{i}"
    assert a[2] == b[2], f"probs mismatch @{i}"
print("  -> 单跑与混跑 6 个位置的 token / 抽样值 / 概率分布全部逐位一致 ✓")

print("== 3. 中途加入会话 ==")
sid_first = call("POST", "/api/sessions",
                 {"prompt": [5, 6], "seed": 77, "length": 5})["sid"]
call("POST", "/api/advance", {})
call("POST", "/api/advance", {})
sid_second = call("POST", "/api/sessions",
                  {"prompt": [8], "seed": 88, "length": 5})["sid"]
r3 = call("POST", "/api/advance", {})
assert r3["batch_size"] == 2, r3
print(f"  加入后下一轮 batch_size={r3['batch_size']} ✓")
first_before = call("GET", f"/api/sessions/{sid_first}")["positions"]
call("POST", "/api/advance", {})
first_after = call("GET", f"/api/sessions/{sid_first}")["positions"]
# 历史位置不变。
assert first_after[: len(first_before)] == first_before
print("  先跑会话的历史留档在新会话加入后保持不变 ✓")

print("== 4. 回查：已生成位置与 pending 位置 ==")
info = call("GET", f"/api/sessions/{sid_second}/positions/1")
assert info["status"] == "ready" and info["kind"] == "generated"
assert abs(sum(info["probs"]) - 1.0) < 1e-12
assert info["chosen"] == info["token"]
print(f"  已生成位置: u={info['sample']:.10f} -> token {info['chosen']}, "
      f"候选数={len(info['probs'])} ✓")
pend = call("GET", f"/api/sessions/{sid_second}/positions/5")
assert pend["status"] == "pending"
print("  未输出位置返回 pending ✓")

print("== 5. 合批审计 ==")
batches = call("GET", "/api/batches")["batches"]
for b in batches[-6:]:
    print(f"  round {b['round']}: batch_size={b['batch_size']}")
assert all(isinstance(b["batch_size"], int) and b["batch_size"] >= 1 for b in batches)

print("\n全部端到端检查通过。")
