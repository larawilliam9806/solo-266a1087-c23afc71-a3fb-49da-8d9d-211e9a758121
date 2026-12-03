/* 单页前端：会话管理、逐轮推进、按位置回查抽样留档。 */
"use strict";

const state = {
  sessions: [],
  selectedSid: null,
};

async function api(path, options = {}) {
  const resp = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const body = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    throw new Error(body.error || `HTTP ${resp.status}`);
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
    const head = el("div", { class: "session-head" }, [
      el("strong", { text: s.sid }),
      el("span", { class: "badge", text: s.done ? "已完成" : `已生成 ${s.generated}/${s.max_length}` }),
      el("span", { class: "hint", text: `seed=${s.seed} · 轮次=${s.rounds}` }),
    ]);
    const promptLine = el("div", { class: "hint", text: `提示：[${s.prompt.join(", ")}]` });
    const tokensLine = el("div", { class: "tokens", text: `序列：[${s.tokens.join(", ")}]` });

    const grid = el("div", { class: "pos-grid" });
    const totalPlanned = s.prompt.length + s.max_length;
    for (let pos = 0; pos < totalPlanned; pos++) {
      const isGenerated = pos >= s.prompt.length;
      const ready = pos < s.tokens.length;
      const cls = ready ? (isGenerated ? "pos gen" : "pos prompt") : "pos pending";
      const label = ready ? String(s.tokens[pos]) : "…";
      const btn = el("button", { class: cls, title: ready ? `位置 ${pos}` : `位置 ${pos}：尚未生成` , text: label });
      btn.addEventListener("click", () => inspect(s.sid, pos));
      grid.appendChild(btn);
    }
    container.appendChild(el("div", { class: "session" }, [head, promptLine, tokensLine, grid]));
  }
}

async function inspect(sid, position) {
  state.selectedSid = sid;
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

  const meta = el("div", { class: "inspect-meta" }, [
    el("span", { class: `badge ${data.kind}` , text: data.kind === "prompt" ? "提示位置" : "抽样生成" }),
    el("span", { text: `该位置 token = ${data.token}` }),
  ]);
  box.appendChild(meta);

  if (data.kind === "generated") {
    box.appendChild(el("p", {
      class: "sample-line",
      text: `抽样值 u = ${data.sample.toFixed(8)}（均匀 [0,1)）→ 命中 token ${data.chosen}`,
    }));
  } else {
    box.appendChild(el("p", { class: "hint", text: "提示位置由输入给定，不产生抽样值；下表为模型在该位置预测下一 token 的候选分布。" }));
  }

  const table = el("table", { class: "prob-table" });
  table.appendChild(el("thead", {}, [
    el("tr", {}, [
      el("th", { text: "候选 token" }),
      el("th", { text: "概率" }),
      el("th", { text: "分布" }),
    ]),
  ]));
  const tbody = el("tbody");
  const maxProb = Math.max(...data.probs);
  data.probs.forEach((p, idx) => {
    const widthPct = maxProb > 0 ? (p / maxProb) * 100 : 0;
    const isChosen = data.kind === "generated" && idx === data.chosen;
    const row = el("tr", { class: isChosen ? "chosen" : "" }, [
      el("td", { text: String(idx) }),
      el("td", { text: p.toExponential(6) }),
      el("td", {}, [
        el("div", { class: "bar-wrap" }, [
          el("div", { class: "bar", style: `width:${widthPct.toFixed(2)}%` }),
        ]),
      ]),
    ]);
    tbody.appendChild(row);
  });
  table.appendChild(tbody);
  box.appendChild(table);
}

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
    await api("/api/sessions", {
      method: "POST",
      body: JSON.stringify({ prompt, seed, length }),
    });
    await refreshSessions();
  } catch (err) {
    alert(err.message);
  }
});

document.getElementById("advance-btn").addEventListener("click", async () => {
  const info = document.getElementById("advance-info");
  try {
    const result = await api("/api/advance", { method: "POST", body: "{}" });
    info.textContent = result.batch_size === 0
      ? "没有进行中的会话"
      : `本轮合批 ${result.batch_size} 条会话，各推进 1 个 token`;
    await refreshSessions();
  } catch (err) {
    info.textContent = `错误：${err.message}`;
  }
});

refreshSessions().catch((err) => {
  document.getElementById("sessions").textContent = err.message;
});
