# LAB34 训练期误差预算终止（2026-12-01，判定 X）

## 1 目的与假设

把训练期终止从「只看 z（anchor_pos / ee_body_pos ±0.25 m）」改成「看跟踪精度」：mpkpe > 20 cm 或 root_xy > 20 cm 连续 0.5 s 即终止。假设：终止项与评估主尺（QC@20）对齐后，同样的数据与算力能把 QC@20 从 far 基线的 0.491 拉起来。

**答案：假设被证伪，而且方向是反的**——QC@20 从 0.491 掉到 **0.055**，完成度 0.999 → 0.166，判定 **(X)**：终止项把训练 episode 砍成 1–3.5 s 的碎片，策略只学到了「唯一不会被砍的那段动作」。

## 2 协议（与 LAB31 far 逐项相同，只多一个终止项）

- 数据：fight1 S3 0–20 s（999 帧）+ dance1 0–20 s（1000 帧）+ dance1 100–120 s（1000 帧）= 3 段 / 2999 帧
- 训练：3000 iter × 4096 envs × seed 0，热启动 scratch/model_49999.pt，终点 iter 52998，实际墙钟 **1:33:40**（单 iter 1.89 s）
- ckpt：arms/budget/logs/g1_tracking/2026-12-01_10-47-10_lab34-budget/model_52998.pt，sha256 前缀 **d723e145**
- 新增终止项：mpkpe 或 root_xy > 20 cm，连续 25 步（0.5 s @50 fps）→ 终止（time_out=False），启动豁免 25 步
- 评估 25 次：w040 × 种子 101–110；w000 / w100 × 101–105；held-out fight1 120–140 s × 101–105
- env.yaml 与 LAB31 far 的 diff 为空（唯一差异是新终止项由脚本运行时挂上）→ 单因素成立

## 3 命令

```bash
cd ~/embodiedAI/supermimic-replica/ai-ws/supermimic-dsh
LAB34_RUN=runs/20261201-001-lab34-budget bash scripts/lab34_budget.sh build
LAB34_RUN=runs/20261201-001-lab34-budget bash scripts/lab34_budget.sh train
LAB34_RUN=runs/20261201-001-lab34-budget bash scripts/lab34_budget.sh eval
LAB34_RUN=runs/20261201-001-lab34-budget bash scripts/lab34_budget.sh audit
LAB34_RUN=runs/20261201-001-lab34-budget bash scripts/lab34_budget.sh report
```

## 4 预注册判据（讲义 §1，跑之前写死）

(X) 自检门（w000 或 w100）QC@20 或完成度 < 0.95，或主探针完成度 < 0.30；(A) QC@20 ≥ 0.75 且完成度 ≥ 0.90；(B) QC@20 0.60–0.75 或完成度 0.60–0.90；(C) QC@20 ≤ 0.60。基线 far：完成度 0.999、QC@20 0.491。

## 5 结果

### 5.1 主探针 w040（10 种子）

| 臂 | 完成度 | QC@15 | QC@20 | QC@25 | TTFB@20 中位 (s) | MPKPE (cm) | root (cm) | 虚拟预算终止 / rollout |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| far（基线） | 0.999 | 0.266 | **0.491** | 0.705 | 1.68 | 20.9 | 20.2 | 6.60 |
| budget | **0.166** | 0.024 | **0.055** | 0.090 | 0.66 | 18.7 | 15.7 | 0.90 |

配对差（budget − far）：QC@20 均值 **−0.436**，**0/10** 为正（逐种子 −0.381…−0.486）。

> 0.90 不是「更少爆预算」：本臂平均只活 3.3 s，样本里没有足够长的段落去凑出 0.5 s 连续越界；对照 far 的 6.60 必须与完成度一起读。

### 5.2 训练窗自检与 held-out（各 5 种子）

| 窗口 | 完成度 | QC@20 | MPKPE (cm) | root (cm) |
| --- | --- | --- | --- | --- |
| w000（dance1 0–20 s，训练段） | **0.999** | **0.924** | 9.3 | 7.9 |
| w100（dance1 100–120 s，训练段） | **0.109** | **0.031** | 25.1 | 23.5 |
| held-out fight1 120–140 s | 0.023 | 0.014 | 7.5 | 1.7 |

### 5.3 训练曲线（与 far 对照）

| 指标（终值） | far | budget |
| --- | --- | --- |
| Mean episode length | **318.3 步（6.4 s）** | **167.4 步（3.3 s）** |
| Mean reward | 21.46 | 6.84 |
| Episode_Termination/error_budget | —（无此项） | **9.83 / iter**（占终止 49%，见 5.4） |
| Episode_Termination/motion_end | 6.92 | 12.00 |

### 5.4 audit（训练等价环境，64 envs × 1000 步，诊断不判分）

| 动作 | episode 数 | 平均 episode | error_budget 占终止 | 全体 env-step 越界比例 |
| --- | --- | --- | --- | --- |
| packed（三段训练片段） | 284 | 3.62 s | **0.493** | 8.7% |
| w040（主探针） | 1053 | **1.17 s** | **0.585** | 34.6% |

## 6 判定与读法：**(X) 终止过狠，且不是「差一点」而是结构性**

1. **(X) 触发**：w100 完成度 0.109、QC@20 0.031，自检门三项不过。主探针 QC@20 0.055，比 (C) 的 0.60 还差一个量级。
2. **选择性存活**：far 的干净 w000 rollout 里 **mpkpe 最大 19.46 cm、越界步数 0**——预算终止在 w000 上从不触发，于是 w000 保住 0.999 / 0.924；w100（关节速度 11.6 rad/s，dance1 里最快）在 far 干净 rollout 里 **14.3% 的步数越界**，且以 ≥0.5 s 的连续段出现 → 终止项在 w100 上几乎每集都触发。训练臂最终只学会「不会被砍的那一段」。
3. **不是「再跑 3000 iter 就能学会」**：把 far 这个已经很好的策略直接放进「训练等价环境 + 新终止项」跑 320 个 episode，平均 episode 从 20 s 掉到 **1.92 s**，82% 的 episode 被 error_budget 终止（64 envs audit 为 2.69 s / 82%）。基线自己就撑不过这个终止项，训练里不存在「先学会、再变准」的路径——每一集都在 1–3 s 处被砍，策略看到的几乎全是启动段。
4. **为什么 (X) 字面给的 1.0 s / 30 cm 也不救**：用 far 的干净 rollout 做离线虚拟终止屏（scripts/lab34_virtual_term.py，5 种子 × 滑动起点）：w040 在 20 cm / 0.5 s 下中位被砍到 **1.4 s**；改 30 cm / 1.0 s 也只到 **5.2 s**（22% 起点能活过 10 s）；th=35/win=50 是 9.2 s；只有 40 cm / 1.0 s 才回到 10.8 s——但 40 cm 已经不是 QC@20 那把尺子。**硬终止按主尺设阈值就必然 starvation，按能活下来设阈值就与主尺脱钩**（D50）。
5. **诊断层面不是脚本 bug**：smoke（3 iter）显示 error_budget 读数 1.33；probe（128 envs 零动作）第 25 步 mpkpe 19.42；audit 的触发率与虚拟屏方向一致；w000 的「不触发」也符合 far 的 max 19.46。终止项按规格工作，坏的是设计。

## 7 异常与坑（本次实际遇到的）

- **w000 好、w100 崩**：不是数据坏了——同一个 npz 在 far 上是 0.999；原因是 w100 快（关节速度 11.6 rad/s vs w000 3.95）→ 误差连续段更长 → 终止项只砍它。
- **训练 episode 停在 167 步**：从 iter 1 的 20 步爬到 180 左右就平台（120–181 之间震荡），最终 167，仅为 far 的 53%。讲义 §2.3 已预告「终值明显低于 250 步要记下来」。
- **虚拟预算终止 0.90 看着比基线好**：是存活变短的假象（分母只有 3.3 s），不能单独引用。
- **report 的判定行**：会列出三个不过的门（w000 QC 0.924、w100 QC 0.031、w100 完成度 0.109），按 (X) 处理，不进 (C)。

## 8 文件

- arms/budget/ — env.yaml、motion_packed/、logs/g1_tracking/2026-12-01_10-47-10_lab34-budget/（model_*.pt、events、onnx；train.log 在 run 根、不入库）
- eval/budget/{w040,w000,w100,heldout}/seed*/ — metrics.csv、summary.json、eval.log
- audit/packed/、audit/w040/ — term_audit.json/md
- audit/virtual_term.md — 离线虚拟终止屏（th × win 表）
- lab34_quality.md / lab34_quality.json / lab34_quality.png — report 产物（主表、逐种子、判定、双面板图）
- train.log — 3000 iter 全量日志（不入库）

## 9 下一步

硬终止这条线**关门**（D50）。下一枪 **LAB35 = 奖励侧**：把主尺写进奖励而不是终止项——新增线性惩罚 r = -mpkpe_cm / 20（权重 1.0，即「每 20 cm 扣 1 单位步奖励」），其余逐项同 far。判据 (A) QC@20 ≥ 0.75 且完成度 ≥ 0.90、(B) 0.60–0.75 或 0.60–0.90、(C) ≤ 0.60、(X) 自检 < 0.95。依据：w040 上 far 的 mpkpe 20.2 里只有 r_mpkpe 5.2（约 75% 是全局漂移），而现有奖励 motion_body_pos 优化的是 root-relative 误差、motion_global_root_pos 的核在 0–20 cm 带几乎是平的（0.5·exp(-d²/0.09)：0 → 20 cm 只掉 0.18），漂移从来没被真正惩罚过。

## 10 追溯

- 提交：feat(lab34) 讲义与工具 **bfcbc3f**；本结果提交见 REPORT §2.5.28
- 协议冻结：LAB31 far 数据 / 3000 iter / 4096 envs / seed 0；评估种子 101–110 与 101–105
- 单因素：env.yaml diff 为空；唯一差异 = 运行时挂上的 error_budget 终止项
- 诊断脚本：scripts/lab34_probe.py（豁免期依据）、scripts/lab34_audit_terms.py（触发率）、scripts/lab34_virtual_term.py（离线阈值×窗口屏）
- 局限：1 个训练 seed；机制论证依赖 far 的 rollout + audit + 虚拟屏，没有梯度范数/视频核验；w100 上虚拟屏（7.2 s）比真实 play 环境（1.92 s）乐观，因为真实 RSI 重启会额外引入瞬态
