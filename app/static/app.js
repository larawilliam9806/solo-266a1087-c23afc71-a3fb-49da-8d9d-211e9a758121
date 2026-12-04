/* 单页前端：会话管理、逐轮推进、待选位置查看/确认、按位置回查抽样留档。 */
"use strict";

const state = {
  sessions: [],
  pending: [],
  selectedSid: null,
  // 每个待选位置当前展示的候选分布与“是否重算”的说明。
  pendingViews: {},
  // 当前正在展示详情的待选位置（避免重复拉取）。
  openPending: null,
};

async function api(path, options = {}) {
  const resp = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const body = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    const err = new Error(body.error || `HTTP ${resp.status}`);
    err.status = resp.status;
    err.body = body;
    throw err;
  }
  return body;
}

function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else node.setAttribute(k, v);
  }
  for (const child of children) node.appendChild(child);
  return node;
}

function forwardNote(usedCache) {
  // 网页需要明确说明本次查看/确认是否重算了前向。
  return usedCache
    ? "本次直接使用服务暂存的前向结果，未重算。"
    : "本次按当时状态重算了一次前向。";
}

function probTable(probs, chosen) {
  const table = el("table", { class: "prob-table" });
  table.appendChild(el("thead", {}, [
    el("tr", {}, [
      el("th", { text: "候选 token" }),
      el("th", { text: "概率" }),
      el("th", { text: "分布" }),
    ]),
  ]));
  const tbody = el("tbody");
  const maxProb = Math.max(...probs);
  probs.forEach((p, idx) => {
    const widthPct = maxProb > 0 ? (p / maxProb) * 100 : 0;
    const isChosen = chosen !== null && chosen !== undefined && idx === chosen;
    tbody.appendChild(el("tr", { class: isChosen ? "chosen" : "" }, [
      el("td", { text: String(idx) }),
      el("td", { text: p.toExponential(6) }),
      el("td", {}, [
        el("div", { class: "bar-wrap" }, [
          el("div", { class: "bar", style: `width:${widthPct.toFixed(2)}%` }),
        ]),
      ]),
    ]));
  });
  table.appendChild(tbody);
  return table;
}

async function refreshAll() {
  await refreshSessions();
  await refreshPending();
}

async function refreshPending() {
  const data = await api("/api/pending");
  state.pending = data.pending;
  renderPending();
}

async function refreshSessions() {
  const data = await api("/api/sessions");
  state.sessions = data.sessions;
  renderSessions();
}

function renderSessions() {
  const container = document.getElementById("sessions");
  container.innerHTML = "";
  if (state.sessions.length === 0) {
    container.appendChild(el("p", { class: "hint", text: "还没有会话，先在上方创建一条。" }));
    return;
  }
  for (const s of state.sessions) {
    const status = s.done
      ? "已完成"
      : s.waiting
        ? `待选：位置 ${s.pending.position} 等确认`
        : `已生成 ${s.generated}/${s.max_length}`;
    const head = el("div", { class: "session-head" }, [
      el("strong", { text: s.sid }),
      el("span", { class: `badge ${s.waiting ? "waiting" : ""}`, text: status }),
      el("span", { class: "hint", text: `seed=${s.seed} · 轮次=${s.rounds}` }),
      s.threshold !== null
        ? el("span", { class: "hint", text: `阈值 ${s.threshold}` })
        : el("span", { class: "hint", text: "无阈值" }),
    ]);
    const promptLine = el("div", { class: "hint", text: `提示：[${s.prompt.join(", ")}]` });
    const tokensLine = el("div", { class: "tokens", text: `序列：[${s.tokens.join(", ")}]` });

    const grid = el("div", { class: "pos-grid" });
    const totalPlanned = s.prompt.length + s.max_length;
    for (let pos = 0; pos < totalPlanned; pos++) {
      const isGenerated = pos >= s.prompt.length;
      const ready = pos < s.tokens.length;
      const isWaiting = s.waiting && pos === s.pending.position;
      const cls = ready ? (isGenerated ? "pos gen" : "pos prompt") : isWaiting ? "pos waiting" : "pos pending";
      const label = ready ? String(s.tokens[pos]) : isWaiting ? "?" : "…";
      let title = `位置 ${pos}`;
      if (!ready && isWaiting) title = `位置 ${pos}：待选中，点击查看候选`;
      else if (!ready) title = `位置 ${pos}：尚未生成`;
      const btn = el("button", { class: cls, title, text: label });
      if (!ready && !isWaiting) btn.disabled = true;
      btn.addEventListener("click", () => {
        if (isWaiting) openPending(s.pending.pending_id);
        else inspect(s.sid, pos);
      });
      grid.appendChild(btn);
    }
    container.appendChild(el("div", { class: "session" }, [head, promptLine, tokensLine, grid]));
  }
}

// ------------------------------------------------------------------ //
// 待选位置：列表 + 候选分布 + 手动/按原规则确认
// ------------------------------------------------------------------ //
function renderPending() {
  const container = document.getElementById("pending-list");
  container.innerHTML = "";
  if (state.pending.length === 0) {
    container.appendChild(el("p", { class: "hint", text: "当前没有待选位置。" }));
    return;
  }
  // 同一待选位置的内联块复用同一个 id，避免重复创建下拉输入框。
  for (const p of state.pending) {
    const cachedNote = p.cached
      ? "服务暂存有该位置的前向结果"
      : "服务暂存的前向结果不在此位置，查看/确认时需要重算";
    const head = el("div", { class: "pending-head" }, [
      el("strong", { text: `${p.pending_id}` }),
      el("span", { class: "badge gen", text: `位置 ${p.position}` }),
      el("span", { class: "hint", text: `会话 ${p.sid} · 输入 token ${p.input_token}` }),
      el("span", { class: "hint", text: `最高概率 ${p.top_prob.toExponential(3)} < 阈值 ${p.threshold}` }),
    ]);
    const note = el("p", { class: "hint", text: cachedNote });
    const actions = el("div", { class: "row" });
    const viewBtn = el("button", { type: "button", class: "secondary", text: "查看候选分布" });
    viewBtn.addEventListener("click", () => openPending(p.pending_id));
    actions.appendChild(viewBtn);
    const block = el("div", { class: "pending-block", "data-pid": p.pending_id }, [head, note, actions]);
    // 每个待选位置可以独立展开：查看后把候选分布就地渲染到它自己的块里，
    // 这样两个断点可以同时看到，而不是只有一个检查器面板。
    if (state.pendingViews[p.pending_id]) {
      const inlineBox = el("div", { class: "inline-view" });
      const view = state.pendingViews[p.pending_id];
      inlineBox.appendChild(el("p", {
        class: `forward-note ${view.used_cache ? "cached" : "recomputed"}`,
        text: `本次查看：${forwardNote(view.used_cache)}（累计重算 ${view.reforward_count} 次）`,
      }));
      inlineBox.appendChild(probTable(view.probs, null));
      const manualRow = el("div", { class: "row manual-row" });
      const tokenInput = el("input", {
        class: `manual-token-${view.pending_id}`, type: "number",
        min: "0", max: String(view.probs.length - 1),
        step: "1", value: String(argmax(view.probs)),
      });
      manualRow.appendChild(el("span", { class: "hint", text: "手选 token：" }));
      manualRow.appendChild(tokenInput);
      const manualBtn = el("button", { type: "button", text: "手动确认（不消耗随机数）" });
      manualBtn.addEventListener("click", () =>
        resolvePending(p.pending_id, "manual", parseInt(tokenInput.value, 10)));
      manualRow.appendChild(manualBtn);
      inlineBox.appendChild(manualRow);
      const sampleBtn = el("button", { type: "button", class: "secondary", text: "按原规则抽样确认" });
      sampleBtn.addEventListener("click", () => resolvePending(p.pending_id, "sample"));
      inlineBox.appendChild(el("div", { class: "row" }, [sampleBtn]));
      block.appendChild(inlineBox);
    }
    container.appendChild(block);
  }
}

async function openPending(pendingId, forceRecompute = false) {
  state.openPending = pendingId;
  state.selectedSid = null;
  const card = document.getElementById("inspector-card");
  const title = document.getElementById("inspector-title");
  const box = document.getElementById("inspector");
  card.hidden = false;
  title.textContent = `待选位置 ${pendingId}`;
  box.innerHTML = '<p class="hint">加载中…</p>';

  let data;
  try {
    data = await api(`/api/pending/${pendingId}${forceRecompute ? "?recompute=1" : ""}`);
  } catch (err) {
    renderPendingError(box, pendingId, err);
    return;
  }
  state.pendingViews[pendingId] = data;
  renderPending();
  renderPendingDetail(box, data);
}

function renderPendingError(box, pendingId, err) {
  box.innerHTML = "";
  const retryable = err.status === 503;
  box.appendChild(el("p", { class: "error-text", text: `${err.message}` }));
  if (retryable) {
    const retryBtn = el("button", { type: "button", text: "在原位置重试重算" });
    retryBtn.addEventListener("click", () => openPending(pendingId));
    box.appendChild(el("div", { class: "row" }, [retryBtn]));
    box.appendChild(el("p", { class: "hint", text: "该待选位置保持原样，重试后会从同一状态重新计算。" }));
  } else {
    box.appendChild(el("p", { class: "hint", text: "该位置已确认或已过期，请刷新待选列表。" }));
    const refreshBtn = el("button", { type: "button", text: "刷新" });
    refreshBtn.addEventListener("click", () => refreshAll());
    box.appendChild(el("div", { class: "row" }, [refreshBtn]));
  }
}

function renderPendingDetail(box, data) {
  box.innerHTML = "";
  box.appendChild(el("div", { class: "inspect-meta" }, [
    el("span", { class: "badge gen", text: `待选 · 位置 ${data.position}` }),
    el("span", { text: `输入 token ${data.input_token} · 最高概率 ${data.top_prob.toExponential(3)} < 阈值 ${data.threshold}` }),
  ]));
  // —— 明确说明本次查看是否重算了前向 ——
  box.appendChild(el("p", {
    class: `forward-note ${data.used_cache ? "cached" : "recomputed"}`,
    text: `本次查看：${forwardNote(data.used_cache)}（累计重算 ${data.reforward_count} 次）`,
  }));

  box.appendChild(el("p", { class: "hint", text: "候选分布（可手动选择任一 token，或按原规则抽样）：" }));
  box.appendChild(probTable(data.probs, null));

  const manualRow = el("div", { class: "row manual-row" });
  // 默认填最高概率 token，工程师可改。
  const tokenInput = el("input", {
    id: "manual-token", type: "number", min: "0", max: String(data.probs.length - 1),
    step: "1", value: String(argmax(data.probs)),
  });
  manualRow.appendChild(el("span", { class: "hint", text: "手选 token：" }));
  manualRow.appendChild(tokenInput);
  const manualBtn = el("button", { type: "button", text: "手动确认（不消耗随机数）" });
  manualBtn.addEventListener("click", () => resolvePending(data.pending_id, "manual", parseInt(tokenInput.value, 10)));
  manualRow.appendChild(manualBtn);
  box.appendChild(manualRow);

  const sampleRow = el("div", { class: "row" });
  const sampleBtn = el("button", { type: "button", class: "secondary", text: "按原规则抽样确认（消耗 1 个随机数）" });
  sampleBtn.addEventListener("click", () => resolvePending(data.pending_id, "sample"));
  sampleRow.appendChild(sampleBtn);
  box.appendChild(sampleRow);
  box.appendChild(el("p", { class: "hint", text: "确认只对当前这个待选位置生效；重复或过期的确认会返回冲突（409）。" }));
}

function argmax(arr) {
  let best = 0;
  for (let i = 1; i < arr.length; i++) if (arr[i] > arr[best]) best = i;
  return best;
}

async function resolvePending(pendingId, mode, token) {
  try {
    const payload = mode === "manual"
      ? { mode, token }
      : { mode };
    const result = await api(`/api/pending/${pendingId}/resolve`, {
      method: "POST",
      body: JSON.stringify(payload),
    });
    delete state.pendingViews[pendingId];
    await refreshAll();
    const box = document.getElementById("inspector");
    document.getElementById("inspector-card").hidden = false;
    document.getElementById("inspector-title").textContent = `已确认 · 位置 ${result.position}`;
    box.innerHTML = "";
    box.appendChild(el("p", {
      class: `forward-note ${result.used_cache ? "cached" : "recomputed"}`,
      text: `本次确认：${forwardNote(result.used_cache)}` +
        `选择方式：${result.mode === "manual" ? "手动选择（未消耗随机数）" : "按原规则抽样（消耗 1 个随机数）"}。`,
    }));
    const rec = result.record;
    box.appendChild(el("div", { class: "inspect-meta" }, [
      el("span", { class: `badge ${rec.rule === "manual" ? "manual" : "gen"}`, text: rec.rule === "manual" ? "手选" : "抽样" }),
      el("span", { text: `该位置 token = ${rec.token}` }),
    ]));
    box.appendChild(probTable(rec.probs, rec.token));
    box.appendChild(el("p", { class: "hint", text: "后续推进将从实际选出的 token 继续。" }));
  } catch (err) {
    if (err.status === 409) {
      // 重复/过期确认：刷新状态，提示冲突。
      delete state.pendingViews[pendingId];
      await refreshAll();
      const box = document.getElementById("inspector");
      document.getElementById("inspector-card").hidden = false;
      document.getElementById("inspector-title").textContent = `确认冲突 · ${pendingId}`;
      box.innerHTML = "";
      box.appendChild(el("p", { class: "error-text", text: `冲突：${err.message}` }));
      box.appendChild(el("p", { class: "hint", text: "确认只对当时看到的待选位置生效；该位置已被确认或已过期，未做任何改动。" }));
    } else if (err.status === 503) {
      // 确认时重算失败：位置保持待选，可在原位置重试。
      await refreshAll();
      const box = document.getElementById("inspector");
      document.getElementById("inspector-card").hidden = false;
      document.getElementById("inspector-title").textContent = `重算失败 · ${pendingId}`;
      box.innerHTML = "";
      box.appendChild(el("p", { class: "error-text", text: `重算前向失败：${err.message}` }));
      const retryBtn = el("button", { type: "button", text: "在原位置重试" });
      retryBtn.addEventListener("click", () => openPending(pendingId));
      box.appendChild(el("div", { class: "row" }, [retryBtn]));
      box.appendChild(el("p", { class: "hint", text: "该待选位置保持原样；重试会从同一状态重新计算。" }));
    } else {
      alert(err.message);
    }
  }
}

// ------------------------------------------------------------------ //
// 已输出位置回查
// ------------------------------------------------------------------ //
async function inspect(sid, position) {
  state.selectedSid = sid;
  state.openPending = null;
  const card = document.getElementById("inspector-card");
  const title = document.getElementById("inspector-title");
  const box = document.getElementById("inspector");
  card.hidden = false;
  title.textContent = `会话 ${sid} · 位置 ${position}`;
  box.innerHTML = '<p class="hint">加载中…</p>';

  const data = await api(`/api/sessions/${sid}/positions/${position}`);
  box.innerHTML = "";

  if (data.status === "pending") {
    box.appendChild(el("p", { class: "pending-text", text: "该位置尚未生成。先点击“推进一轮”产出更多 token 后再回查。" }));
    return;
  }
  if (data.status === "waiting") {
    box.appendChild(el("p", { class: "pending-text", text: "该位置停在待选状态，确认后才会输出。" }));
    box.appendChild(el("p", { class: "hint", text: data.message }));
    const openBtn = el("button", { type: "button", text: "查看候选并确认" });
    openBtn.addEventListener("click", () => openPending(data.pending_id));
    box.appendChild(el("div", { class: "row" }, [openBtn]));
    return;
  }

  const meta = el("div", { class: "inspect-meta" }, [
    el("span", {
      class: `badge ${data.rule === "manual" ? "manual" : data.kind}`,
      text: data.rule === "manual" ? "手选生成" : data.kind === "prompt" ? "提示位置" : "抽样生成",
    }),
    el("span", { text: `该位置 token = ${data.token}` }),
  ]);
  box.appendChild(meta);
  if (data.kind === "prompt") {
    box.appendChild(el("p", { class: "hint", text: "提示位置由输入给定，不产生抽样值；下表为模型在该位置预测下一 token 的候选分布。" }));
  } else {
    // 回查标明选择方式。
    if (data.rule === "manual") {
      box.appendChild(el("p", { class: "sample-line", text: `选择方式：手动选择（未消耗随机数），token ${data.token}` }));
    } else {
      box.appendChild(el("p", {
        class: "sample-line",
        text: `选择方式：按原规则抽样 · u = ${data.sample.toFixed(8)} → 命中 token ${data.chosen}`,
      }));
    }
    if (data.threshold !== null) {
      box.appendChild(el("p", {
        class: "hint",
        text: `该位置曾触发待选阈值（最高概率 ${data.top_prob.toExponential(3)} < ${data.threshold}）；` +
          `${data.cached_forward ? "确认时直接使用暂存前向，未重算" : "确认时按当时状态重算了前向"}。`,
      }));
    }
  }
  box.appendChild(probTable(data.probs, data.chosen));
}

// ------------------------------------------------------------------ //
// 事件绑定
// ------------------------------------------------------------------ //
document.getElementById("create-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  try {
    const prompt = document.getElementById("prompt").value
      .split(",").map((x) => x.trim()).filter((x) => x !== "").map(Number);
    if (prompt.some((x) => !Number.isInteger(x))) {
      throw new Error("提示 token 必须都是整数");
    }
    const seed = Number(document.getElementById("seed").value);
    const length = Number(document.getElementById("length").value);
    const thresholdRaw = document.getElementById("threshold").value.trim();
    const body = { prompt, seed, length };
    if (thresholdRaw !== "") {
      const threshold = Number(thresholdRaw);
      if (!Number.isFinite(threshold) || threshold < 0 || threshold > 1) {
        throw new Error("概率阈值必须在 [0, 1] 内");
      }
      body.threshold = threshold;
    }
    await api("/api/sessions", { method: "POST", body: JSON.stringify(body) });
    await refreshAll();
  } catch (err) {
    alert(err.message);
  }
});

document.getElementById("advance-btn").addEventListener("click", async () => {
  const info = document.getElementById("advance-info");
  try {
    const result = await api("/api/advance", { method: "POST", body: "{}" });
    const parts = [];
    if (result.batch_size === 0) {
      parts.push("没有可推进的会话");
    } else {
      parts.push(`本轮合批 ${result.batch_size} 条会话（一次前向）`);
      parts.push(`自动输出 ${result.advanced} 个 token`);
    }
    if (result.pending.length > 0) parts.push(`新增待选 ${result.pending.length} 个`);
    if (result.skipped_waiting.length > 0) parts.push(`跳过待选会话 ${result.skipped_waiting.length} 条`);
    info.textContent = parts.join("；");
    await refreshAll();
  } catch (err) {
    info.textContent = `错误：${err.message}`;
  }
});

refreshAll().catch((err) => {
  document.getElementById("sessions").textContent = err.message;
});
