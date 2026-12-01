# LAB35 奖励侧精度（r = −mpkpe_cm/20）——run 20261201-002

## 1 目的与假设
把评估主尺 MPKPE 线性写进奖励（`motion_mpkpe_l1 = −mpkpe_cm/20`，weight 1.0），不改终止、不改数据。
假设：同一份 far 数据与算力下，训练能把 w040 的 QC@20 从 0.491 抬起，同时不牺牲完成度。
背景：LAB33 完成度 0.999 的臂 QC@20 只有 0.491–0.589；LAB34 把主尺做成硬终止 → starvation，判定 (X)、硬终止线关门（D50）。

## 2 协议
- 数据：fight1 S3 0–20 s + dance1 0–20 s + dance1 100–120 s（3 段 / 2999 帧），与 LAB31 far 的 `motion_packed` 完全相同。
- 训练：3000 iter × 4096 envs × agent seed 0，热启动 `scratch/model_49999.pt`（sha f1bc404f…f22319），终点 52998。
- 唯一改动：新增奖励项 `motion_mpkpe_l1`（`scripts/lab35_mpkpe_reward.py`，func = `−(compute_mpkpe×100)/20`，weight 1.0）。终止项与 far 完全相同（time_out / motion_end / anchor_pos / anchor_ori / ee_body_pos）。
- 评估：w040 × 种子 101–110；w000/w100 × 101–105；held-out fight1 120–140 s × 101–105（25 次），与 LAB33/34 同协议。
- 主尺：QC@15/20/25 + TTFB@20，辅以完成度 / MPKPE / root（口径 D49）。

## 3 命令
```bash
export LAB35_RUN=runs/20261201-002-lab35-reward
bash scripts/lab35_reward.sh build
bash scripts/lab35_reward.sh train     # 1:34:03 墙钟（/proc/uptime），单 iter ≈1.76 s
bash scripts/lab35_reward.sh eval      # 25 次
bash scripts/lab35_reward.sh report    # 首行「奖励项核验：PASS」
```

## 4 预注册判据（D50 决定 4）
按 (X) → (A) → (B) → (C)：
- **(X)** 训练窗自检门不过（w000/w100 完成度 < 0.95 或 w100 QC@20 < 0.60）或主探针完成度 < 0.30；
- **(A)** QC@20 ≥ 0.75 且完成度 ≥ 0.90；(B) QC@20 0.60–0.75 或完成度 0.60–0.90；(C) QC@20 ≤ 0.60。

## 5 结果（w040 × 种子 101–110）

### 5.1 主表

| 臂 | 完成度 | QC@15 | **QC@20** | QC@25 | TTFB@20 中位 (s) | MPKPE (cm) | root (cm) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| far（基线） | 0.999 | 0.266 | **0.491** | 0.705 | 1.68 | 20.9 | 20.2 |
| reward（本格） | **0.263** | 0.139 | **0.170** | 0.214 | 3.19 | 15.6 | 12.9 |

- 逐种子 QC@20 配对差（reward − far）：均值 **−0.321**（−0.354…−0.289），**0/10 为正**；完成度 0.236–0.280，**0/10 ≥0.90**。
- MPKPE 与 root 都变好（20.9 → 15.6、20.2 → 12.9；去漂移的 r_mpkpe 5.2 → 6.6 略差）。

### 5.2 训练窗与 held-out（各 5 种子）

| 窗口 | 完成度 | QC@20 | MPKPE (cm) | root (cm) | far 对照（完成度 / QC@20） |
| --- | --- | --- | --- | --- | --- |
| w000（in-sample） | 0.999 | **0.998** | 6.9 | 5.8 | 0.999 / 0.998 |
| w100（in-sample，最快片段） | 0.999 | **0.962** | 6.3 | 4.8 | 0.999 / **0.844** |
| held-out fight1 120–140 s | 0.097 | 0.042 | 17.3 | 13.1 | 0.109 / 0.055 |

→ 两个训练窗的完成度都过自检门（0.999 ≥ 0.95），w100 的 QC@20 还从 0.844 抬到 0.962。**自检门不是本次失败原因。**

### 5.3 首段 QC 与提前终止
rollout 在 4.7–5.4 s 被终止后 reset（每条 3–4 次，全部 `ee_body_pos`，`fall_detected=false`）。只看**第一段**（终止前）的 QC@20：

| 臂 | 首段长度 | 首段 QC@20 | 首段 QC 配对差 |
| --- | --- | --- | --- |
| far | 19.96 s | 0.492 | — |
| reward | **4.94 s** | **0.687** | **+0.195**（sd 0.066、se 0.021、t 9.3，10/10 为正） |

→ 奖励**确实抬高了精度**：在被终止前的约 5 s 里，QC@20 比 far 高 0.195；但每 5 s 就被一次 `ee_body_pos` 打断。

### 5.4 为什么提前终止：右腕 z 顶穿 0.25 m
诊断脚本 `scripts/lab35_diag_ee.py`（1 env、w040、种子 101–105，逐步打印四个末端的 z 误差）：

| 种子 | reward 最大 \|z 误差\| | 肢体 | far 最大 \|z 误差\| | 肢体 |
| --- | --- | --- | --- |
| 101 | 0.243 m @4.70 s | right_wrist_yaw | 0.150 m | left_ankle_roll |
| 102 | 0.260 m @5.34 s | right_wrist_yaw | 0.148 m | left_ankle_roll |
| 103 | 0.251 m @4.68 s | right_wrist_yaw | 0.155 m | left_ankle_roll |
| 104 | 0.247 m @4.68 s | right_wrist_yaw | 0.165 m | left_ankle_roll |
| 105 | 0.250 m @4.68 s | right_wrist_yaw | 0.146 m | left_ankle_roll |

5/5 种子都是**右腕**在 4.6–5.4 s 顶到 0.25 m 附近 → 终止。far 的同一窗口最大只有 0.15 m 左右，从未触发。

### 5.5 训练曲线
- Mean episode length 297.4 步（far 318.3）；Mean reward 13.65（far 21.46，低 7.8 即奖励项的量级 −0.42/集 + 更短的集）。
- `Episode_Termination/ee_body_pos` 0.29–0.67 / iter（far 0.29）、`motion_end` 7.3–7.4、`time_out` 5.5；训练期并没有明显更容易触发 ee 终止。
- `Episode_Reward/motion_mpkpe_l1` ≈ −0.42/集（约 −0.0014/步），说明训练后 MPKPE 已在 10–15 cm 量级。

## 6 判定与读法

**判定 (X)**：主探针完成度 **0.263 < 0.30**（预注册的 (X) 门槛），按规则不进入 (A)/(B)/(C)。

但这条 (X) 与 LAB34 的 (X) **不是同一种失败**，别混淆：

1. **不是 starvation**：LAB34 是「终止项把 episode 砍到 1–2 s、策略只学会不被砍的那一段」；本格训练 episode 297 步、两个训练窗 0.999/0.998 与 0.999/0.962，**策略学得很好**。
2. **不是精度崩**：首段 QC@20 0.687 vs far 0.492（+0.195，10/10），MPKPE 20.9 → 15.6，root 20.2 → 12.9。奖励把「平均误差」压下去了。
3. **是 mean vs max 错配**：奖励罚的是 **14 个 body 的平均** MPKPE，终止看的是 **4 个末端里最大的 z 误差**。平均项让误差从全体摊到单个肢体（右腕 z 24–26 cm），一旦某个肢体顶到 0.25 m，episode 就结束。10/10 种子、0 次倒地、全部 `ee_body_pos` → 系统性、可复现。
4. **代价可读**：完成度 0.999 → 0.263；QC@20 0.491 → 0.170（后者是「整段 20 s、含 3–4 次 reset」的口径，首段口径反而是 +0.195）。

一句话：**奖励把「平均跟得准」换来了「右腕偶尔顶穿终止线」，于是完成度归零。**

## 7 异常与协议核对
- 训练：3000 条 `Iteration time`、墙钟 **1:34:03**（1.76 s/iter）；ckpt `model_52998.pt` sha **67c50f04…4ab97d**。
- `env.yaml` 与 `runs/20261129-002-lab31-nearfar/arms/far/env.yaml`：删掉 `motion_mpkpe_l1` 后 **diff 为空**（单因素成立）；`terminations` 五项与 far 相同、无 `error_budget`。
- 评估：25 个 `summary.json`（w040 ×10、w000/w100/heldout ×5），`motion_file` 指向正确的 20 s 窗口。
- 无跌倒（`fall_detected=false` 全 10 条）；eval 只调 `ee_body_pos` 一项重置。
- 报告脚本的判定分支用 D50 的区间定义（far 自身 w100 QC@20 0.844，所以自检门的 QC 门槛取 0.60 而非 0.95；见讲义 §1）。

## 8 文件
- `arms/reward/logs/g1_tracking/2026-12-01_18-09-14_lab35-reward/`：ckpt、params/env.yaml、params/agent.yaml、git diff 快照（train.log 不入库）
- `train.log`（本地，不入库）
- `eval/reward/{w040,w000,w100,heldout}/seed*/{metrics.csv,summary.json,eval.log}`
- `lab35_quality.md` / `lab35_quality.json` / `lab35_quality.png`
- 图副本：`outputs/figures/lab35_reward.png`

## 9 下一步
LAB36（单因素）：奖励里加一项 **逐末端 z 的最大值**——`motion_ee_z_l1 = −max_{4 ee}(|z_err|)/0.25`，weight 1.0，其余全同本格。
机制依据：终止看 max、奖励看 mean；把 max 写进奖励后，预计右腕 z 不再顶线，完成度回到 ≥0.90，同时保留本格在首段拿到的精度。
判据（A）完成度 ≥0.90 且 QC@20 ≥0.60；（B）完成度 ≥0.90 且 QC@20 <0.60；（C）完成度 0.30–0.90；（X）完成度 <0.30 或自检门不过。

## 10 追溯
- 上一格：`runs/20261201-001-lab34-budget/`（判定 X，D50）
- 基线：`runs/20261129-002-lab31-nearfar/eval/far/`
- 判分：`scripts/lab35_report.py`（QC/TTFB 由 `scripts/lab33_quality.py` 的口径函数计算）
- 诊断：`scripts/lab35_diag_ee.py`
- 决策：D51；报告：REPORT §2.5.29
