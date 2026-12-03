# -*- coding: utf-8 -*-
"""
内置固定权重的自回归小模型。

模型是一个词元级 Elman RNN 语言模型：

    e_t        = E[x_t]
    h_t        = tanh(e_t @ W_x + h_{t-1} @ W_h + b)
    logits_t   = h_t @ V + c
    probs_t    = softmax(logits_t)

所有权重都由固定种子 MODEL_WEIGHT_SEED 经 np.random.RandomState 确定性生成，
进程启动即固定，任何请求都不会改变它（模型不参与训练）。

为保证“单跑”和“多会话合批混跑”逐位一致，所有前向都收敛到同一个
单序列原语 `_forward_one`：合批前向只是对该原语逐行循环并堆叠结果。
因此一条序列无论处在批量大小 1 还是 N 中，参与的每一次浮点运算完全相同，
不依赖 BLAS 对不同矩阵形状选择不同内核。
"""

from __future__ import annotations

import numpy as np

# 词表大小、隐层维度与权重种子都固定，保证任何环境下模型完全相同。
VOCAB_SIZE = 16
EMBED_DIM = 12
HIDDEN_DIM = 24
MODEL_WEIGHT_SEED = 20261203


def _orthogonal(rng: np.random.RandomState, rows: int, cols: int) -> np.ndarray:
    """生成正交矩阵（QR 分解），裁剪到目标形状。"""
    n = max(rows, cols)
    a = rng.normal(loc=0.0, scale=1.0, size=(n, n))
    q, r = np.linalg.qr(a)
    # 去掉 QR 分解对角符号的任意性，使结果仅由输入决定。
    q = q * np.sign(np.diag(r))
    return np.ascontiguousarray(q[:rows, :cols], dtype=np.float64)


def _softmax_row(logits: np.ndarray) -> np.ndarray:
    """单行数值稳定 softmax。"""
    shifted = logits - np.max(logits)
    exp = np.exp(shifted)
    return exp / np.sum(exp)


class TinyRNNLM:
    """固定权重的小型 RNN 语言模型。"""

    def __init__(self) -> None:
        rng = np.random.RandomState(MODEL_WEIGHT_SEED)
        # 嵌入矩阵：小尺度高斯。
        self.embed = rng.normal(0.0, 0.5, size=(VOCAB_SIZE, EMBED_DIM))
        # 循环/输入/输出权重：正交初始化，数值更稳定。
        self.w_x = _orthogonal(rng, EMBED_DIM, HIDDEN_DIM)
        self.w_h = _orthogonal(rng, HIDDEN_DIM, HIDDEN_DIM)
        self.b_h = rng.normal(0.0, 0.1, size=HIDDEN_DIM)
        self.v = _orthogonal(rng, HIDDEN_DIM, VOCAB_SIZE)
        self.b_v = rng.normal(0.0, 0.1, size=VOCAB_SIZE)
        # 冻结：任何代码路径都不允许写入权重。
        for w in (self.embed, self.w_x, self.w_h, self.b_h, self.v, self.b_v):
            w.setflags(write=False)
        self.initial_hidden = np.zeros(HIDDEN_DIM, dtype=np.float64)

    def _forward_one(
        self,
        token: int,
        hidden: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """单序列单步前向，整个系统唯一的前向计算原语。"""
        x = self.embed[token]                                  # (E,)
        pre = x @ self.w_x + hidden @ self.w_h + self.b_h      # (H,)
        new_hidden = np.tanh(pre)
        logits = new_hidden @ self.v + self.b_v                # (V,)
        probs = _softmax_row(logits)
        return logits, probs, new_hidden

    def forward_batch(
        self,
        tokens: np.ndarray,
        hidden: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        一次合批前向：对每条序列各推进一步，只调用这一个批量入口。

        参数
        ----
        tokens : (B,) int64       本步各序列的输入 token
        hidden : (B, H) float64   各序列进入本步前的隐状态

        返回
        ----
        logits : (B, V)
        probs  : (B, V)           逐行 softmax，行和为 1
        new_hidden : (B, H)
        """
        batch = int(tokens.shape[0])
        logits_rows = []
        probs_rows = []
        hidden_rows = []
        for i in range(batch):
            logits, probs, new_hidden = self._forward_one(int(tokens[i]), hidden[i])
            logits_rows.append(logits)
            probs_rows.append(probs)
            hidden_rows.append(new_hidden)
        return (
            np.stack(logits_rows),
            np.stack(probs_rows),
            np.stack(hidden_rows),
        )

    def feed_prompt(self, prompt: list[int]) -> tuple[np.ndarray, list[np.ndarray]]:
        """
        处理提示词，返回最终隐状态与每个提示位置的预测分布（供回查）。
        走批量大小为 1 的同一合批入口，与混跑路径运算完全一致。
        """
        hidden = self.initial_hidden[None, :].copy()            # (1, H)
        prompt_probs: list[np.ndarray] = []
        for tok in prompt:
            tokens = np.asarray([tok], dtype=np.int64)
            _, probs, hidden = self.forward_batch(tokens, hidden)
            prompt_probs.append(probs[0].copy())
        return hidden[0].copy(), prompt_probs


# 进程级单例：权重只构造一次，且永不变更。
MODEL = TinyRNNLM()
