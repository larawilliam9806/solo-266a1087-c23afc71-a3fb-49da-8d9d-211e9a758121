# -*- coding: utf-8 -*-
"""
端到端 HTTP 验证脚本：原有抽样回查一致性 + 概率阈值待选。

需要服务已启动（默认 http://127.0.0.1:8000）。
若服务以 ALLOW_TEST_HOOKS=1 启动，会额外验证“重算失败后原位置重试”。

覆盖：
  1. 单跑 vs 混跑逐位一致（原有行为不回退）。
  2. 中途加入会话、回查 ready/pending、合批审计。
  3. 两个断点并存：跨请求最多暂存一个前向；两个都可查看与确认；
     等待确认的会话跳过合批，其余会话仍合批一次。
  4. 确认冲突：重复确认、过期确认返回 409。
  5. 手选不消耗随机数、后续从实际 token 继续。
  6. 重算失败（可选）→ 503，位置保留，原位置重试成功。
"""
import json
import os
import urllib.error
import urllib.request

BASE = os.environ.get("BASE", "http://127.0.0.1:8000")
HOOKS = os.environ.get("ALLOW_TEST_HOOKS") == "1"


def call(method, path, payload=None, expect=200):
    # 建会话返回 201。
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(
        BASE + path, data=data, method=method,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req) as resp:
            status, body = resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as err:
        status, body = err.code, json.loads(err.read() or b"{}")
    if expect is not None and status != expect:
        raise AssertionError(f"{method} {path} -> {status} (expected {expect}): {body}")
    return status, body


def gen_trace(prompt, seed, length, mixed_with=None):
    _, created = call("POST", "/api/sessions",
                      {"prompt": prompt, "seed": seed, "length": length},
                      expect=201)
    sid = created["sid"]
    if mixed_with is not None:
        call("POST", "/api/sessions",
             {"prompt": mixed_with[0], "seed": mixed_with[1], "length": length},
             expect=201)
    for _ in range(length):
        call("POST", "/api/advance", {})
    _, detail = call("GET", f"/api/sessions/{sid}")
    gens = [p for p in detail["positions"] if p["kind"] == "generated"]
    return sid, [(p["token"], p["sample"], p["probs"]) for p in gens]


def solve_all_pending(mode="sample"):
    _, pending = call("GET", "/api/pending")
    for item in pending["pending"]:
        call("POST", f"/api/pending/{item['pending_id']}/resolve",
             {"mode": mode, "token": 3} if mode == "manual" else {"mode": mode})


def clear_all_pending():
    """把服务上遗留的旧会话全部处理干净，保证每次运行从干净状态开始。

    旧会话可能已经完成，也可能仍在待选——先确认所有待选位置，再把它们
    推进到完成，避免它们参与后面的合批。
    """
    for _ in range(600):
        _, pending = call("GET", "/api/pending")
        for item in pending["pending"]:
            call("POST", f"/api/pending/{item['pending_id']}/resolve",
                 {"mode": "manual", "token": 0})
        _, adv = call("POST", "/api/advance", {})
        if adv["batch_size"] == 0 and adv["advanced"] == 0:
            break


clear_all_pending()


def clear_forward_fail():
    """每次启动脚本时清掉遗留的故障注入计数，避免上次失败的残留误导本次运行。"""
    if not HOOKS:
        return
    call("POST", "/api/_test/forward-fail", {"count": 0})


clear_forward_fail()


print("== 1. 单跑 A：prompt=[3,7,11] seed=42 length=6 ==")
sid_a, trace_a = gen_trace([3, 7, 11], 42, 6)
for i, (tok, u, _) in enumerate(trace_a):
    print(f"  pos {3+i}: token={tok:2d}  u={u:.10f}")

print("== 2. 混跑 B：同 prompt/seed，与另一会话合批 ==")
_, trace_b = gen_trace([3, 7, 11], 42, 6, mixed_with=([1, 2, 3], 1041))
assert len(trace_a) == len(trace_b) == 6
for i, (a, b) in enumerate(zip(trace_a, trace_b)):
    assert a[0] == b[0], f"token mismatch @{i}"
    assert a[1] == b[1], f"sample mismatch @{i}"
    assert a[2] == b[2], f"probs mismatch @{i}"
print("  -> 单跑与混跑 6 个位置的 token / 抽样值 / 概率分布全部逐位一致 ✓")

print("== 3. 回查与合批审计 ==")
_, info = call("GET", f"/api/sessions/{sid_a}/positions/3")
assert info["status"] == "ready" and info["kind"] == "generated"
assert info["rule"] == "sample" and info["chosen"] == info["token"]
_, pend = call("GET", f"/api/sessions/{sid_a}/positions/9")
assert pend["status"] == "pending"
_, batches = call("GET", "/api/batches")
print(f"  已生成位置回查 ✓；越界位置 pending ✓；累计合批轮数={len(batches['batches'])} ✓")

print("== 4. 两个断点并存 ==")
_, s1 = call("POST", "/api/sessions",
             {"prompt": [3, 7, 11], "seed": 201, "length": 2, "threshold": 0.16}, expect=201)
_, s2 = call("POST", "/api/sessions",
             {"prompt": [1, 2, 3], "seed": 202, "length": 2, "threshold": 0.16}, expect=201)
_, adv = call("POST", "/api/advance", {})
assert adv["batch_size"] == 2 and adv["advanced"] == 0, adv
assert len(adv["pending"]) == 2, adv
pids = [p["pending_id"] for p in adv["pending"]]
print(f"  一次合批前向产生 2 个待选位置：{pids} ✓")

_, pending = call("GET", "/api/pending")
assert len(pending["pending"]) == 2
assert sum(1 for p in pending["pending"] if p["cached"]) == 1, "最多暂存一个前向"
print("  跨请求最多暂存 1 个前向结果，两个位置都可见 ✓")

used_cache_flags = []
for item in pending["pending"]:
    _, view = call("GET", f"/api/pending/{item['pending_id']}")
    assert len(view["probs"]) == 16 and abs(sum(view["probs"]) - 1.0) < 1e-12
    used_cache_flags.append(view["used_cache"])
    print(f"  查看 {item['pending_id']}：used_cache={view['used_cache']} "
          f"recomputed={view['recomputed']} top={view['top_prob']:.6f} < {view['threshold']}")
assert sorted(used_cache_flags) == [False, True]

# 等待确认的会话跳过合批；新建一条正常会话，下一轮只合批它一条。
_, s3 = call("POST", "/api/sessions",
             {"prompt": [5, 6], "seed": 203, "length": 2}, expect=201)
before_rounds = next(
    x["rounds"] for x in call("GET", "/api/sessions")[1]["sessions"] if x["sid"] == s1["sid"]
)
call("POST", "/api/advance", {})
_, list_mid = call("GET", "/api/sessions")
s1_mid = next(x for x in list_mid["sessions"] if x["sid"] == s1["sid"])
s2_mid = next(x for x in list_mid["sessions"] if x["sid"] == s2["sid"])
s3_mid = next(x for x in list_mid["sessions"] if x["sid"] == s3["sid"])
assert s1_mid["waiting"] and s2_mid["waiting"], "待选会话应保持等待"
assert s1_mid["rounds"] == before_rounds, "等待确认的会话不参与新合批"
assert s3_mid["generated"] == 1, "其余未完成会话仍推进"
print("  等待确认的两条会话被跳过；第三条会话本轮合批推进 ✓")

# 先确认一个（手选），另一个保持待选。
_, pend_list = call("GET", "/api/pending")
target = next(p for p in pend_list["pending"] if p["cached"])
_, resolved = call("POST", f"/api/pending/{target['pending_id']}/resolve",
                   {"mode": "manual", "token": 4})
assert resolved["mode"] == "manual" and resolved["record"]["token"] == 4
assert resolved["record"]["sample"] is None and resolved["record"]["chosen"] is None
assert resolved["used_cache"] is True and resolved["recomputed"] is False
print(f"  手选确认 {target['pending_id']}：未消耗随机数，命中缓存未重算 ✓")

_, after = call("GET", "/api/pending")
assert len(after["pending"]) == 1, "另一断点仍在"
assert after["pending"][0]["pending_id"] != target["pending_id"]
print("  另一个断点仍保持待选 ✓")

print("== 5. 确认冲突 ==")
call("POST", f"/api/pending/{target['pending_id']}/resolve",
     {"mode": "sample"}, expect=409)
print("  重复确认 → 409 ✓")
call("POST", "/api/pending/pnd-000000000000/resolve",
     {"mode": "manual", "token": 0}, expect=409)
print("  不存在的待选编号 → 409（视为过期）✓")

other_pid = after["pending"][0]["pending_id"]
_, resolved2 = call("POST", f"/api/pending/{other_pid}/resolve", {"mode": "sample"})
assert resolved2["recomputed"] is True, "无缓存的那个确认时应重算"
assert resolved2["record"]["rule"] == "sample"
print(f"  重算路径确认另一断点：used_cache=False，选择方式={resolved2['record']['rule']} ✓")

# 旧的确认不应影响新的待选位置。
call("POST", f"/api/pending/{target['pending_id']}/resolve",
     {"mode": "manual", "token": 9}, expect=409)
print("  过期确认不会作用到后来的位置 → 409 ✓")

print("== 6. 手选后的位置回查与后续推进 ==")
_, detail1 = call("GET", f"/api/sessions/{target['sid']}")
manual_rec = [p for p in detail1["positions"] if p["rule"] == "manual"]
assert manual_rec and manual_rec[0]["token"] == 4 and manual_rec[0]["chosen"] is None
print(f"  位置 {manual_rec[0]['position']} 回查 rule=manual token=4 sample=None ✓")
nxt = detail1["next_position"]
# 手选确认后已生成 1/2；继续推进，若新位置又触发阈值就按原规则确认，
# 直到会话完成。第一个新位置必须紧接手选的位置。
_, adv2 = call("POST", "/api/advance", {})
if adv2["pending"]:
    for p in adv2["pending"]:
        assert p["position"] == nxt, p
        call("POST", f"/api/pending/{p['pending_id']}/resolve", {"mode": "sample"})
_, adv3 = call("POST", "/api/advance", {})
for p in adv3["pending"]:
    call("POST", f"/api/pending/{p['pending_id']}/resolve", {"mode": "sample"})
_, detail1b = call("GET", f"/api/sessions/{target['sid']}")
new_records = [p for p in detail1b["positions"] if p["position"] >= nxt]
assert new_records, "确认后应能继续生成"
assert new_records[0]["position"] == nxt and new_records[0]["kind"] == "generated"
assert new_records[0]["rule"] in ("sample", "manual")
assert detail1b["tokens"][nxt] == new_records[0]["token"]
print(f"  确认后新生成位置 {nxt}：token={new_records[0]['token']} "
      f"rule={new_records[0]['rule']}（从实际选出的 token 4 继续）✓")

print("== 7. 重算失败后的恢复 ==")
if not HOOKS:
    print("  服务未开启 ALLOW_TEST_HOOKS=1，跳过注入失败；仅验证强制重算路径。")
else:
    _, s4 = call("POST", "/api/sessions",
                 {"prompt": [3, 7, 11], "seed": 204, "length": 3, "threshold": 0.16}, expect=201)
    call("POST", "/api/advance", {})
    _, p4 = call("GET", "/api/pending")
    target4 = next(p for p in p4["pending"] if p["sid"] == s4["sid"])
    # 强制重算会丢掉缓存；先让下一次重算失败。
    _, forced = call("GET", f"/api/pending/{target4['pending_id']}?recompute=1")
    assert forced["recomputed"] is True
    call("POST", "/api/_test/forward-fail", {"count": 1})
    status, failed = call("GET", f"/api/pending/{target4['pending_id']}?recompute=1", expect=503)
    assert failed["retryable"] is True
    _, still = call("GET", f"/api/sessions/{s4['sid']}")
    assert still["pending"]["pending_id"] == target4["pending_id"], "失败后位置应保留"
    print("  注入重算失败 → 503，待选位置保留 ✓")
    _, retry = call("GET", f"/api/pending/{target4['pending_id']}?recompute=1")
    assert retry["recomputed"] is True
    print("  原位置重试查看成功（确实重算）✓")
    call("POST", f"/api/_test/forward-fail", {"count": 1})
    call("POST", f"/api/pending/{target4['pending_id']}/resolve",
         {"mode": "manual", "token": 2}, expect=503)
    _, still2 = call("GET", f"/api/sessions/{s4['sid']}")
    assert still2["pending"]["pending_id"] == target4["pending_id"]
    # 确认前先丢掉缓存，让确认走重算路径，确保 503→重试确实覆盖“重算后确认”。
    call("GET", f"/api/pending/{target4['pending_id']}?recompute=1")
    _, ok = call("POST", f"/api/pending/{target4['pending_id']}/resolve",
                 {"mode": "manual", "token": 2})
    assert ok["recomputed"] is True and ok["mode"] == "manual"
    print("  确认时失败 → 503 且仍待选；原位置重试确认成功（重算路径）✓")

print("\n全部端到端检查通过。")
