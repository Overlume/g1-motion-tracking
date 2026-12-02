# LAB38 far 第二训练 seed（seed 1）：统计加固（判定 X）

> 单因子：同数据 / 同 3000 iter / 同 4096 envs / 同热启动 / 同终止项 / 同 25 次评估，只把 agent seed 从 0 换成 1。目标不是找更好的策略，而是给「far 基线 0.999 / 0.491」加一根误差棒。

## 1. 目的与假设

far 臂（fight1 S3 0–20 s + dance1 0–20 s + dance1 100–120 s，3 段 / 2999 帧，无奖励新增项）是 D53 锁定的交付基线：w040 完成度 **0.999**、QC@20 **0.491**、TTFB@20 1.68 s。但这只是 **agent seed 0** 的一次训练。

假设：如果「3 段就够」与「完成度 0.999」是配方性质而不是某个 seed 的运气，那么 seed 1 应复现完成度 ≥0.90、|ΔQC@20| ≤0.10。

## 2. 协议与核验

| 项 | far（seed 0，LAB31） | far_s1（seed 1，本 run） |
|---|---|---|
| 数据 | fight1 S3 0–20 s + dance1 0–20 s + dance1 100–120 s（3 段 / 2999 帧） | **相同**（packed sha 一致） |
| 训练 | 3000 iter × 4096 envs × seed 0，热启动 `scratch/model_49999.pt`（sha f1bc404f），终点 52998 | **只改 seed = 1** |
| 奖励 / 终止 / 事件 | M4 默认（无 mpkpe_l1 / 无 ee_z_l1 / 无 error_budget） | **相同**（terminations 逐行相同、rewards 无新增项） |
| 评估 | w040 × 101–110；w000 / w100 × 101–105；held-out fight1 120–140 s × 101–105 | **相同** |
| 主尺 | 完成度 + QC@20 + TTFB@20（D49） | **相同** |

协议核验 **PASS**：`env.yaml seed=1`；terminations 与 far 逐行相同；rewards 无 `motion_mpkpe_l1` / `motion_ee_z_l1`；packed 三件 sha 与 far 一致（joint_pos `ef17613d`、joint_vel `9f00204a`、motion_ends `843f0482`）。

训练：3000 iter，墙钟 **1:33:57**（均值 1.88 s/iter）；ckpt `model_52998.pt` sha **41c6858d…**；评估 25 次（w040 10 + w000/w100/held-out 各 5）。

## 3. 命令

```bash
cd ~/embodiedAI/supermimic-replica/ai-ws/supermimic-dsh
export LAB38_RUN=runs/20261202-003-lab38-far-s1
bash scripts/lab38_seed.sh build
bash scripts/lab38_seed.sh train
bash scripts/lab38_seed.sh eval
bash scripts/lab38_seed.sh report
```

## 4. 结果

### 4.1 主探针 w040（10 种子，逐种子配对）

| 臂 | 完成度 | QC@15 | **QC@20** | QC@25 | TTFB@20 中位 (s) | 末段存活 (s) | MPKPE (cm) | root (cm) |
|---|---|---|---|---|---|---|---|---|
| far（seed 0，基线） | 0.999 | 0.266 | **0.491** | 0.705 | 1.68 | 19.96 | 20.9 | 20.2 |
| far_s1（seed 1） | **0.800** | 0.371 | **0.454** | 0.518 | **4.28** | 14.37 | 18.3 | 17.0 |
| Δ（s1 − s0） | **−0.199** | +0.105 | **−0.037** | −0.187 | +2.60 | −5.59 | −2.6 | −3.1 |

配对 QC@20：均值 **−0.037**，10 个种子里 **6 个为正**（102/105/106/107/108/109），4 个为负（101/103/104/110）。

### 4.2 逐种子：完成度是**双峰**，不是整体下降

| seed | 完成度 | QC@20 | 首次终止原因 | 首次终止 (s) | 最远 motion_frame |
|---|---|---|---|---|---|
| 101 | 0.699 | 0.237 | `ee_body_pos` | 6.04 | 699 |
| 102 | **0.999** | 0.603 | `motion_end` | 19.98 | 999 |
| 103 | 0.301 | 0.213 | `ee_body_pos` | 6.02 | 301 |
| 104 | 0.301 | 0.231 | `ee_body_pos` | 6.02 | 301 |
| 105 | **0.999** | 0.594 | `motion_end` | 19.98 | 999 |
| 106 | **0.999** | 0.602 | `motion_end` | 19.98 | 999 |
| 107 | **0.999** | 0.601 | `motion_end` | 19.98 | 999 |
| 108 | **0.999** | 0.618 | `motion_end` | 19.98 | 999 |
| 109 | **0.999** | 0.611 | `motion_end` | 19.98 | 999 |
| 110 | 0.702 | 0.226 | `ee_body_pos` | 5.98 | 702 |

- **6/10 种子跑满 20 s**（完成度 0.999、QC@20 0.594–0.618）；**4/10 在 5.96–6.04 s 被 `ee_body_pos` 终止**（腕部 z 越 0.25 m），其中 101/110 在 reset 后的重放里跑到 14 s 再死，103/104 重放也死在 6.0 s。
- 终止时 `pelvis_z = 0.772 m` → **不是摔倒**，是末端（腕）z 越界，与 LAB35/LAB36 同一个终止项。
- 103/104 的后续重放还在 11.2 / 12.04 / 17.2 / 17.24 s 复发，说明是某一段参考动作（约 6 s 附近）的稳态越界，不是启动瞬态。

### 4.3 训练窗与 held-out（各 5 种子，旁观）

| 窗口 | 完成度 | QC@20 | MPKPE (cm) | root (cm) |
|---|---|---|---|---|
| w000 far | 0.999 | 0.998 | 8.8 | 7.9 |
| w000 far_s1 | 0.999 | **0.995** | 8.4 | 7.7 |
| w100 far | 0.999 | 0.844 | 11.6 | 10.4 |
| w100 far_s1 | 0.999 | **0.922** | 8.3 | 7.2 |
| held-out far | 0.109 | 0.055 | 19.9 | 18.2 |
| held-out far_s1 | 0.103 | 0.020 | 23.0 | 20.3 |

训练窗（尤其 w100 快片段）反而更好；held-out 完成度与 far 同量级（0.103 vs 0.109），QC@20 更低（0.020 vs 0.055）。

### 4.4 训练期

3000 iter，1:33:57，均值 1.88 s/iter（LAB31 far 约 1.9 s/iter，一致）；无 OOM、无中断续训。

## 5. 判定

**(X)** —— 预注册判据的第一道门未过：w040 完成度 **0.800 < 0.90**（自检门本身 PASS：w000 0.999/0.995、w100 0.999/0.922）。

注意：|ΔQC@20| = **0.037 ≤ 0.10**，如果只看 QC@20 会判 (A)；但预注册规则是「完成度先过硬门」，所以判 (X)。这不是协议坏了（协议核验 PASS），而是**「0.999」本身不可复现**：4/10 评估种子在 6.0 s 被腕 z 终止。

## 6. 判读

1. **完成度不是均值下降，是双峰。** 同一策略在 6 个评估种子上跑满 20 s，在 4 个种子上 6 s 就终止；平均值 0.800 没有描述任何一个种子。
2. **失败族是腕 z，不是摔倒。** 终止项全是 `ee_body_pos`、`pelvis_z` 0.772 m；重放仍在 6.0/11.2/12.0/17.2 s 复发 → 稳态越界，不是 startup transient。
3. **QC@20 的均值巧合接近（0.454 vs 0.491，Δ −0.037），但分布换了。** 干净 6 个种子 QC@20 = 0.594–0.618，高于 far 的 0.441–0.528；失败的 4 个只有 0.21–0.24。
4. **MPKPE/root 不能横向比较。** summary 的 MPKPE 是整段 1000 步平均，终止后 env 静默 reset 并从头重放，不同 seed 覆盖的运动相位不同（干净种子 20.5–22.2 cm ≈ far 20.9；失败种子终止前 13.3–17.1 cm）。所以不能说 seed 1「更准」。
5. **训练没坏。** w000 0.995、w100 0.922（far 0.844）、held-out 完成度 0.103 与 far 0.109 同量级；问题集中在 w040 的 ~6 s 段与腕 z 终止线。

## 7. 异常与协议核对

- 协议核验 PASS（见 §2）；`env.yaml` 顶层 `seed: 1`，terminations 与 far 逐行相同，packed 三件 sha 与 far 一致。
- 评估口径按 D49：QC 分母是整段步数、终止后的步不进分子；completion 用 furthest `motion_frame`（因为 done 后 env 会 reset 并从头播放，不能拿 step 数当进度）。
- 4 个失败种子在终止前的 MPKPE 只有 13.3–17.1 cm，root 11.6–15.8 cm → 身体误差不大，腕 z 是唯一越界项。
- 本 run 的 README 模板由 `lab38_seed.sh build` 生成，判分时按实测重写（本文件）。

## 8. 文件

- `arms/far_s1/`：`logs/g1_tracking/2026-12-02_15-16-00_lab38-far-s1/`（ckpt `model_52998.pt` sha `41c6858d…`、params/env.yaml、tensorboard）、`motion_packed/`
- `eval/far_s1/{w040,w000,w100,heldout}/seed*/`：逐帧 `metrics.csv` + `summary.json`（25 份，不入库）
- `lab38_quality.md|json|png`：报告三件套；`outputs/figures/lab38_seed.png` 为同图副本
- `train.log`：训练日志（不入库）

## 9. 下一步

- **D54**：交付按 **两个训练 seed** 报：seed 0 = 0.999 / 0.491；seed 1 = 0.800 / 0.454（6/10 干净种子 0.999 / 0.594–0.618，4/10 在 6.0 s 被 `ee_body_pos` 终止）。不再加第三 seed（2 h 成本不改变「完成度是双峰」这一结论），转交付收尾。
- 收尾不改冻结协议、不再开新实验方向；只做文档与仓库整理（README、REPORT 结论、图、ARTIFACT_INDEX）。

## 10. 追溯

- 训练：2026-12-02 15:16 起，3000 iter / 4096 envs / seed 1，墙钟 1:33:57，ckpt sha `41c6858d874e8ad18d47…`；训练脚本 `scripts/lab27_multiclip_train.py --seed 1`（`scripts/lab38_seed.sh train` 调用）。
- 评估：`scripts/lab38_seed.sh eval`，种子 101–110（w040）与 101–105（w000/w100/held-out）。
- 判分：`scripts/lab38_report.py --run runs/20261202-003-lab38-far-s1 --figure`；协议核验与 (A)/(B)/(C)/(X) 判定见 `lab38_quality.json`。
- 对照：`runs/20261129-002-lab31-nearfar/eval/far`（seed 0）、`runs/20261130-002-lab33-quality`（QC@20 口径）。
