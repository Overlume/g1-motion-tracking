# LAB36 奖励对齐终止：mpkpe L1 + 逐末端 z 最大值（判定 C）

## 1. 目的与假设

LAB35（D51）证明：把「14 body 平均 MPKPE」线性写进奖励能把 w040 **首段** QC@20 从 far 的 0.492 抬到 **0.687**（10/10），但每条 rollout 在 4.7–5.4 s 被 `ee_body_pos` 终止（4 末端最大 \|z 误差\| > 0.25 m，主犯 right_wrist_yaw 0.243–0.260 m），整段完成度掉到 0.263。

**假设**：终止看的是「4 末端里最大的 z 误差」，奖励罚的是「14 body 平均」——mean vs max 错配。若在奖励里补一项同式子的 `−(max_{4 ee}|z_err|)/0.25`，策略就会同时被推向「平均准」和「最差肢体不顶线」，完成度应回到 ≥0.90，QC@20 仍高于 far。

## 2. 协议（单因素：只加一项奖励）

| 项 | LAB35 reward（上格） | LAB36 eez（本格） |
|---|---|---|
| 数据 | fight1 S3 0–20 s + dance1 0–20 s + dance1 100–120 s（3 段 / 2999 帧） | **相同**（packed 的 joint_pos/joint_vel sha 一致：ef17613d / 9f00204a） |
| 训练 | 3000 iter × 4096 envs × seed 0，热启动 `scratch/model_49999.pt`，终点 52998 | **相同**（实测 3000 条 Iteration time，均值 1.896 s/iter） |
| 奖励 | 9 项 + `motion_mpkpe_l1`（1.0，scale_cm 20） | **+ `motion_ee_z_l1`（1.0，scale_m 0.25）** |
| 终止项 | time_out / motion_end / anchor_pos / anchor_ori / ee_body_pos | **相同（无 error_budget）** |
| 评估 | w040 × 101–110、w000/w100 × 101–105、held-out × 101–105 | **相同（25 个目录）** |
| 主尺 | 完成度 + QC@20 + TTFB@20，辅 MPKPE/root（D49 / D51） | **相同** |

ckpt：`runs/20261201-003-lab36-eez/arms/eez/logs/g1_tracking/2026-12-02_09-32-56_lab36-eez/model_52998.pt`，sha256 `c9db502c942551807e93b9ba0549864ffb38e2ae461d26f109ea4af9ec2f4244`。

`env.yaml` 与 LAB35 reward 臂的 diff：只多 `rewards.motion_ee_z_l1`（weight 1.0、scale_m 0.25、func `lab36_ee_z_reward.ee_z_max_l1`），以及 `motion_file` 指向本 run 的 packed 目录（内容 sha 相同）。

## 3. 命令

```bash
export LAB36_RUN=runs/20261201-003-lab36-eez
bash scripts/lab36_reward.sh build
bash scripts/lab36_reward.sh train
bash scripts/lab36_reward.sh eval
bash scripts/lab36_reward.sh report
```

## 4. 结果

### 4.1 主探针 w040（10 种子）

| 臂 | 完成度 | QC@15 | QC@20 | QC@25 | TTFB@20 中位 (s) | 末段存活 (s) | MPKPE (cm) | root (cm) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| far（基线） | 0.999 | 0.266 | 0.491 | 0.705 | 1.68 | 19.96 | 20.9 | 20.2 |
| reward（LAB35） | 0.263 | 0.139 | 0.170 | 0.214 | 3.19 | 4.94 | 15.6 | 12.9 |
| **eez（本格）** | **0.300** | **0.159** | **0.184** | **0.252** | **3.15** | **5.86** | **17.9** | **15.6** |

逐种子配对：eez − reward **+0.014**（8/10 为正）；eez − far **−0.307**（0/10 为正）。

### 4.2 训练窗与 held-out（各 5 种子）

| 窗口 | 完成度 | QC@20 | MPKPE (cm) | root (cm) |
| --- | --- | --- | --- | --- |
| w000 | 0.999 | 0.998 | 6.5 | 5.3 |
| w100 | 0.999 | 0.981 | 6.1 | 4.6 |
| held-out fight1 120–140 s | 0.108 | 0.078 | 15.8 | 10.8 |

自检门 PASS（w000/w100 完成度 0.999、w100 QC@20 0.981 > 0.60）。

### 4.3 为什么还是 (C)：z 越界是「尖峰」，不是「漂移」

用 `scripts/lab36_diag_zspike.py` 把 `ee_body_pos` 阈值临时放到 100 m（不终止），跑 8 s、逐步记录 4 末端 \|z 误差\| 的最大值（种子 101–103）：

| 臂 | 首次 >0.20 | 首次 >0.25 | 8 s 均值 max\|z\| | 8 s 峰值 max\|z\| |
| --- | --- | --- | --- | --- |
| far | 无 | 无 | 0.065–0.068 m | 0.148–0.155 m |
| reward（LAB35） | 4.62–4.70 s | 4.70–5.36 s | 0.107–0.130 m | **0.41–0.68 m** |
| eez（本格） | 5.68–6.00 s | 5.96–6.00 s | **0.090–0.098 m** | **0.33–0.39 m** |

读法：

1. eez 的奖励**确实起作用**：8 s 均值 max\|z\| 从 0.107–0.130 压到 **0.090–0.098**（−25%），首次越界从 4.62 s 推到 **5.96 s**，所以完成度 0.263 → 0.300、末段存活 4.94 → 5.86 s。
2. 但**越界是 1–2 帧的尖峰**（0.33–0.39 m），不是持续漂移；越界后马上 reset（整段 3 次 reset，`reset_terms` 全是 `ee_body_pos`）。
3. 尖峰发生在 **参考动作最快的一段**：dance1 40–60 s 的 frame 291（t=5.82 s）最大关节速度 **13.67 rad/s**（本窗口 0–280 帧最大 14.04 rad/s，出现在 t=3.26 s），eez 的越界正好压在 5.96 s。

### 4.4 量级：为什么这一项压不住尖峰

训练末期（iter 3000）的 Episode_Reward（逐 step 均值）：`motion_mpkpe_l1 = −0.428`、`motion_ee_z_l1 = −0.107`，而 Mean reward ≈ 11.7–13.5。即：

- ee-z 项在总回报里只占 **约 1%**（0.107 / 13.5），梯度量级比 mpkpe 项小 4 倍；
- 越界尖峰只持续 1–2 步，摊到 episode 均值里 <0.001；而 episode 恰好在尖峰处被截断 —— 惩罚出现在「终止那一刻」，对回报的贡献几乎为零（截断之后没有未来），策略学不到「提前 0.5 s 收住」。

## 5. 判定

**(C)** 完成度 0.300（0.30–0.90 区间）：只解决了一半——奖励确实把越界推迟约 1 s、把均值 z 误差压了 25%，但尖峰仍在、仍在 6.0 s 附近被 `ee_body_pos` 砍掉；QC@20 0.184 仍只有 far（0.491）的 37%。

预注册判据（D51 决定 3，跑前写死）：(A) 完成度 ≥0.90 且 QC@20 ≥0.60；(B) 完成度 ≥0.90 且 QC@20 <0.60；(C) 完成度 0.30–0.90；(X) <0.30 或自检门不过。

## 6. 判读（四条）

1. **假设只对了一半**。mean vs max 错配是真的（把 max 写进奖励后均值误差降了 25%），但 max 项在当时序上仍然被平均：越界是尖峰 + 截断，惩罚落在终止时刻，学不到。
2. **不是数据问题、不是自检问题**：自检 w000/w100 都 0.999，held-out 反而从 far 的 0.055 升到 0.078；packed 数据 sha 与上两格一致。
3. **与 LAB34/35 是同一条线的三个点**：硬终止（LAB34，X）→ 平均奖励（LAB35，X）→ max 奖励（LAB36，C）。每次修补都把越界推迟约 1 s、把完成度抬约 0.04，但离 far 的 0.999 还差一个量级。
4. **far 仍是目前「完成度 × 精度」的最佳折中**（0.999 / 0.491）。任何「提精度」的改动都必须同时回答「怎么不被 ee 线砍」，否则 QC 提升只是把时间从 20 s 换成 6 s。

## 7. 异常与排查

- **report 的 reward 列与 LAB35 记录不同**：LAB35 的 `eval/reward` 若被清理，report 会打 `[warn] reward@w040 没有 rollout`，此时以本 README 的 far / eez 两列为准；本次两列都在，reward 列与 LAB35 发布值一致（0.263 / 0.170 / 4.94）。
- **eval 每条 rollout 仍 3 次 reset**：seed101 的 `summary.json` 显示 reset_steps [297, 597, 897]、reset_terms 全是 `ee_body_pos`，`fall_detected=false` —— 不是摔倒，是 z 线。
- **训练比 LAB35 慢 0.1 s/iter**：1.896 vs 1.76–1.9 s，属正常波动（同机、无并发任务）。

## 8. 文件

- `arms/eez/`：训练日志、`params/env.yaml`、`model_52998.pt`（train.log 不入库）
- `eval/eez/{w040,w000,w100,heldout}/seed*/`：25 个 `metrics.csv` + `summary.json`（eval 目录不入库，按 .gitignore）
- `lab36_quality.md|json|png`：本格判分表、逐种子数据、图
- 代码：`scripts/lab36_ee_z_reward.py`（奖励项）、`lab36_reward_train.py`、`lab36_reward.sh`、`lab36_report.py`、`lab36_diag_zspike.py`（尖峰诊断）

## 9. 下一步

- 见 D52 的三个选项；推荐 **LAB37 = 同一形状、把 `motion_ee_z_l1` 权重从 1.0 提到 4.0**（按本格实测两项量级 0.428 : 0.107 ≈ 4 定标），单因素、成本 ≈2 h；若仍 (C)，奖励侧关门。
- 不建议再改终止（D50 已关门）、不再加数据（D48 已关门）。

## 10. 追溯

- 提交：见 `git log --oneline`（`feat(lab36): ...`）
- 判分脚本：`scripts/lab36_report.py`（读本目录 `eval/eez`，对 far 与 LAB35 reward）
- 诊断脚本：`scripts/lab36_diag_zspike.py`（3 臂 × 3 种子，输出见 §4.3）
