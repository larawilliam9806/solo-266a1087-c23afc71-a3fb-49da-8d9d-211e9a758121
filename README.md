# 随机续写 · 抽样回查 · 概率阈值待选（Flask + NumPy 小模型）

一个可回查抽样过程的自回归续写演示：输入提示 token、随机种子和续写长度，
逐轮推进生成；网页上可点击任一已输出位置，查看当时的候选概率分布、
均匀抽样值 u 和命中的 token。未输出的位置显示“尚未生成”。

支持续写途中加入第二条会话，每轮只做一次合批前向；同样的提示与种子，
单跑和混跑时每个位置的输出与抽样值完全一致。

每个会话还可设置一个**概率阈值**：下一步候选分布里的最高概率低于阈值时，
会话先停在“待选”状态，保留当时的输出与随机数进度，等工程师查看候选分布后
手动选 token（不消耗随机数）或按原规则抽样；确认只对当时看到的那个待选位置
生效，重复或过期确认返回冲突。

## 模型

- 内置固定权重的词元级 Elman RNN 语言模型（`app/model.py`）：
  嵌入 → `tanh(xW_x + hW_h + b)` → 线性输出 → softmax。
- 词表 16、嵌入维度 12、隐层 24；权重由固定种子 `20261203` 经
  `np.random.RandomState` 确定性生成，进程启动即冻结，不参与训练。
- 所有前向收敛到同一个单序列原语 `_forward_one`，合批前向只是逐行调用并
  堆叠结果。因此一条序列无论处在批量大小 1 还是 N 中，参与的浮点运算完全
  相同，不依赖 BLAS 对不同矩阵形状选择不同内核 —— 这是单跑/混跑逐位一致
  的数值基础。

## 一致性保证（为什么单跑和混跑必然一致）

1. 每个会话持有独立的 `np.random.RandomState(seed)`，抽样随机流只属于该会话，
   与同批有多少其他会话无关。
2. 模型前向对批量大小不敏感（见上，逐行同一原语）。
3. 抽样规则固定：`u = rng.random_sample()`，在概率累积分布上
   `searchsorted` 命中 token；u 与全量概率分布一并留档。
4. 所以同提示 + 同种子下，第 k 个生成位置的概率分布、u、选中 token
   在单跑与混跑中逐位相同（自测已断言，含 `array_equal` 级别的浮点比对）。
5. 阈值待选不打破这一点：停在待选时随机数流完全没有前进；按原规则确认时
   才取出那一个 u。因此“阈值拦下再按原规则确认”与“不设阈值一口气跑完”
   逐位一致（自测已断言）。
6. 手选跳过抽样，该位置留档 `rule="manual"`、`sample=null`，后续从实际选出的
   token 继续，随机数流只少了那一次本该消耗的抽样。

## 每轮一次合批前向

`POST /api/advance` 收集所有**未完成且不在待选**的会话，一次调用
`MODEL.forward_batch` 完成整轮前向，再逐会话判定阈值/抽样：

- 最高候选概率低于阈值的会话：停在待选状态，本轮不产出 token；
- 其余会话：各自用本会话 RNG 抽样并产出 token。

等待确认的会话跳过后续合批；其余未完成会话每轮仍然只做一次合批前向。
`GET /api/batches` 可审计每轮的批量大小、被跳过的会话与新建的待选位置。
若本轮没有任何可推进的会话，则 `batch_size=0`、不调用前向。

## 待选状态：跨请求最多暂存一个前向

- 产生待选位置时，服务把该步的完整前向结果（logits / probs / new_hidden）
  放进一个容量为 1 的进程内缓存（按产生顺序驱逐）；
- 因此“跨请求最多暂存一个待选位置的前向结果”，但**所有**待选位置仍可查看和
  确认：没有缓存的那些位置，查看/确认时按它自己保存的 `(input_token,
  hidden_before)` 重算一次**单条**前向（批量大小 1，与原合批中的那一行运算
  完全一致）。
- 重算失败（HTTP 503）时待选位置保持原样，网页提供“在原位置重试重算”；
  重试成功前不会写入任何记录、也不会消耗随机数。
- 网页上每次查看/确认都会注明“本次直接使用服务暂存的前向结果，未重算”或
  “本次按当时状态重算了一次前向”；位置回查也会记录确认时是否重算。

## 确认语义

- 每个待选位置有独立的 `pending_id`，确认请求必须携带它。
- 确认只作用于该 id 指明的那个位置；不会“顺便”确认同会话后来的新位置。
- 同一位置重复确认、确认从未存在的 `pnd-*`、确认已过期（已被确认/已不存在）
  的位置 → HTTP 409，响应里 `status:"conflict"`。
- `mode:"manual"` 需给出 `token`（0–15），不消耗随机数；`mode:"sample"` 不接受
  `token`，按原规则从该位置概率分布抽样并消耗一个随机数。

## API

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET  | `/` | 单页前端 |
| GET  | `/healthz` | 健康检查 |
| POST | `/api/sessions` | 建会话，body：`{"prompt":[3,7],"seed":42,"length":6,"threshold":0.16}`；`threshold` 可省略（不设阈值） |
| GET  | `/api/sessions` | 会话列表（含 `waiting` / `pending` 摘要） |
| GET  | `/api/sessions/<sid>` | 会话详情（含每个位置的留档） |
| GET  | `/api/sessions/<sid>/positions/<pos>` | 回查某位置；未生成 `status:"pending"`，待选 `status:"waiting"` |
| GET  | `/api/pending` | 所有待选位置摘要（`cached` 表示是否占用唯一暂存位） |
| GET  | `/api/pending/<pid>` | 查看候选项候选分布；`?recompute=1` 丢弃缓存强制重算 |
| POST | `/api/pending/<pid>/resolve` | 确认，body：`{"mode":"manual","token":4}` 或 `{"mode":"sample"}` |
| POST | `/api/advance` | 推进一轮（一次合批前向；待选会话跳过） |
| GET  | `/api/batches` | 历轮合批记录（审计用） |

错误约定：400 参数错误；404 未知会话/未知 id；409 确认冲突；503 重算前向失败
（`retryable:true`，可在原位置重试）。

## 运行

### Docker Compose（推荐）

```bash
docker compose up --build
# 打开 http://localhost:8000
```

gunicorn 固定单 worker + 多线程：会话状态在进程内存中，store 内有锁保护。

### 本地直接运行

```bash
pip install -r requirements.txt
python -m gunicorn --bind 0.0.0.0:8000 --workers 1 --threads 4 app:app
# 或开发模式：python -m flask --app app run --port 8000
```

## 自测

```bash
python -m unittest tests.test_app -v
# 服务启动后（建议 ALLOW_TEST_HOOKS=1 启动，以覆盖故障注入）：
ALLOW_TEST_HOOKS=1 python -m gunicorn --bind 0.0.0.0:8000 --workers 1 --threads 4 app:app
ALLOW_TEST_HOOKS=1 python tests/e2e_check.py
```

`ALLOW_TEST_HOOKS=1` 会注册 `POST /api/_test/forward-fail {"count":N}`，
让接下来的 N 次重算前向失败；默认关闭（请求返回 403）。
注意端到端脚本会在同一个服务进程里累积会话，脚本开头会把遗留的待选位置
全部确认并推进到完成，因此可以重复运行。

unit 测试覆盖：权重固定且只读、批量大小不影响数值、单跑/混跑逐位一致、
中途加入会话（历史不变 + 每轮一次前向）、回查 ready/pending/waiting、
阈值待选（状态与 RNG 保留、手选不耗随机数、按原规则确认逐位一致）、
两个断点并存（仅一个缓存前向、两个都可查看/确认）、确认冲突/过期、
重算失败后原位置重试、HTTP 参数校验与 409/503 语义。

## 目录

```
app/
  __init__.py        Flask 路由、参数校验、错误映射、自测开关
  model.py           固定权重 RNN 小模型与合批前向
  store.py           会话存储、独立 RNG、阈值待选、合批推进、位置留档
  templates/index.html
  static/app.js, style.css
tests/
  test_app.py        unittest 自测
  e2e_check.py       HTTP 端到端验证脚本
Dockerfile, docker-compose.yml, requirements.txt
```

## 已知边界

- 状态保存在单进程内存中，重启即清空；水平扩多 worker 会破坏共享状态，
  因此 Compose 固定 1 个 worker。
- 续写长度上限 512（`app/store.py:MAX_LENGTH`）。
- 跨请求暂存的前向结果只有 1 份；更多待选位置需要按需重算（结果与暂存时
  逐位一致，只是多花一次单条前向）。
- 已确认待选位置的记忆有界（`RESOLVED_HISTORY = 128`）；很久以前确认过的
  `pnd-*` 再次确认仍按“过期”返回 409。
- 阈值在建会话时固定，之后不能修改。
