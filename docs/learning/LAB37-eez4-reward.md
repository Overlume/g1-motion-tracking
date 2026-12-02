# LAB37 ee-z 奖励定标：权重 1.0 → 4.0（单因素）

> 归属：方法侧第五格（奖励）。零新数据、一臂训练（≈1 h 35）+ 25 次评估（≈20 min）。上一格 LAB36（D52）证明「逐末端 z 最大惩罚」方向对、量级不够：均值 max|z| 压了 25%、越界推迟 1.3 s，但 1–2 帧尖峰仍把 rollout 砍在 6 s 附近。这一格只做一次**定标**：同形状，把 `motion_ee_z_l1` 的权重从 1.0 提到 4.0。

## 0 这一格要回答什么

### 0.1 已知（LAB34 → LAB36，D50 → D52）

| 尝试 | 改动 | w040 完成度 | QC@20 | 判定 |
|---|---|---|---|---|
| LAB34 | 主尺做成硬终止（mpkpe/root >20 cm 连续 0.5 s） | 0.166 | 0.055 | (X) starvation |
| LAB35 | 奖励 `−mpkpe_cm/20`（w 1.0） | 0.263 | 0.170 | (X)：首段 0.687，但 4.7–5.4 s 被 `ee_body_pos` 砍 |
| LAB36 | 再加 `−max_{4 ee}(|z_err|)/0.25`（w 1.0） | **0.300** | **0.184** | (C)：均值 −25%、越界 +1.3 s，尖峰仍在 |
| far | 无奖励项 | 0.999 | 0.491 | 基线（最佳折中） |

LAB36 的尖峰诊断（`scripts/lab36_diag_zspike.py`，关掉 ee 终止跑 8 s，3 臂 × 3 种子）：far 全程 <0.20（均值 0.065–0.068、峰值 0.148–0.155）；LAB35 均值 0.107–0.130、峰值 0.41–0.68、首越 4.62–4.70 s；LAB36 均值 **0.090–0.098**、峰值 0.33–0.39、首越 **5.68–6.00 s**。训练末期 `Episode_Reward/motion_ee_z_l1 = −0.107` vs `motion_mpkpe_l1 = −0.428`、总回报 ≈11.7–13.5 → ee-z 项只占 ≈1%、梯度小 4 倍。

### 0.2 这一格的问题

把 `motion_ee_z_l1` 的权重从 1.0 提到 **4.0**（= 两项量级比 0.428 : 0.107 ≈ 4），**其他一律不动**：w040 的完成度能不能从 0.300 回到 ≥0.90，同时 QC@20 仍高于 far 的 0.491？

### 0.3 做法（单因素）

| 项 | LAB36 eez（上格） | LAB37 eez4（本格） |
|---|---|---|
| 数据 | fight1 S3 0–20 s + dance1 0–20 s + dance1 100–120 s（3 段 / 2999 帧） | **相同** |
| 训练 | 3000 iter × 4096 envs × seed 0，热启动 `scratch/model_49999.pt`，终点 52998 | **相同** |
| 奖励 | `motion_mpkpe_l1`（w 1.0）+ `motion_ee_z_l1`（w **1.0**） | **只把 ee-z 权重改成 4.0** |
| 终止项 | time_out / motion_end / anchor_pos / anchor_ori / ee_body_pos | **相同** |
| 评估 | w040 × 101–110、w000/w100 × 101–105、held-out × 101–105 | **相同** |
| 主尺 | 完成度 + QC@20 + TTFB@20（D49 / D52） | **相同** |

### 0.4 为什么是 4.0，而不是继续扫 2.0 / 8.0

4.0 不是拍脑袋：LAB36 训练末期两项的 Episode_Reward 是 0.428 : 0.107 ≈ 4，把 ee-z 项拉到与 mpkpe **同量级**是唯一有依据的定标点。若这一格仍 (C)/(X)，按 D52 决定 3，**奖励侧精度路线关门**（不再做权重扫描、不再换奖励形状），结论写成「在冻结 ee 终止线与 3 段数据下，奖励侧无法同时拿到完成度与 QC@20」。

## 1 预注册判据（先写死，跑完不许改）

主探针 w040 × 种子 101–110，按 **(X) → (A) → (B) → (C)** 判（与 LAB36 相同，D52 决定 2）：

| 标签 | 条件 | 读法 |
|---|---|---|
| **(X)** | w000/w100 完成度 < 0.95，或 w100 QC@20 < 0.60，或主探针完成度 < 0.30 | 权重 4.0 把策略带崩 |
| **(A)** | 完成度 ≥ 0.90 且 QC@20 ≥ 0.60 | 定标成功 |
| **(B)** | 完成度 ≥ 0.90 且 QC@20 < 0.60 | 完成度回来、精度没抬起 |
| **(C)** | 完成度 0.30–0.90 | 仍未破尖峰 |

参照：far 0.999 / 0.491；LAB35 0.263 / 0.170；LAB36 **0.300 / 0.184**（末段存活 5.86 s）。自检门参照：far 自身 w000 0.999 / 0.998、w100 0.999 / 0.844。

## 2 步骤（照抄，编号写死）

> 都在项目根目录 `~/embodiedAI/supermimic-replica/ai-ws/supermimic-dsh` 下执行。GPU 6 GB，训练期间不要同时跑别的 GPU 任务。RUN 写死为 `runs/20261202-002-lab37-eez4`（跨天开跑只许改日期编号）。

### 2.1 进目录、定 RUN（30 秒）

```bash
cd ~/embodiedAI/supermimic-replica/ai-ws/supermimic-dsh
git log --oneline -1
git status --porcelain
export LAB37_RUN=runs/20261202-002-lab37-eez4
echo "$LAB37_RUN"
```

预期：`git log` 顶部是 LAB37 工具那条提交；`git status` 为空；`echo` 打出 `runs/20261202-002-lab37-eez4`。

### 2.2 build（10 秒，不占 GPU）

```bash
bash scripts/lab37_reward.sh build
```

预期：打印 5 个数据 sha、热启动 sha，以及 `奖励项：mpkpe_l1 = -mpkpe_cm/20.0（w 1.0）+ ee_z_l1 = -max_ee|z_err|/0.25 m（w 4.0）`；`$LAB37_RUN/README.md` 已生成。任何 `缺数据` 先停下报告。

### 2.3 train（≈1 h 35，可中断）

```bash
bash scripts/lab37_reward.sh train
```

- 开跑前几行必须看到：`[lab36] 新增奖励项 motion_ee_z_l1：... 权重 4.00`（用的是 LAB36 的训练脚本，日志前缀仍是 `[lab36]`）；`[lab36] 奖励项` 里两项都在；`终止项` 无 `error_budget`。
- 训练中自检：`grep -E "Episode_Reward/motion_(mpkpe_l1|ee_z_l1)|Mean reward|Mean episode length" $LAB37_RUN/train.log | tail`。ee_z_l1 应约为 LAB36 的 4 倍量级（−0.4 左右）。
- 断了原样重跑同一条（`--resume` 从最新 ckpt 续）。

### 2.4 eval（25 次，≈20 min，占 GPU）

```bash
bash scripts/lab37_reward.sh eval
```

预期：ckpt 必须是 `model_52998.pt`（脚本检查 iter ≥ 52998 并打印 sha）；依次 w040 × 101–110、w000/w100 × 101–105、held-out × 101–105；重复执行 skip 已有 `summary.json`。

### 2.5 report（<1 min）

```bash
bash scripts/lab37_reward.sh report
```

预期：首行 **奖励项核验：PASS**（mpkpe weight 1.0 / scale_cm 20.0；ee_z weight **4.0** / scale_m 0.25；terminations 无 error_budget），然后四臂主表（far / reward / eez(w1.0) / eez4(w4.0)）、训练窗 / held-out、逐种子、判定；产物 `$LAB37_RUN/lab37_quality.md|json|png`。

### 2.6 填 README 并交回（5 min）

把 `$LAB37_RUN/lab37_quality.md` 的 **§1 主表 + §4 判定**贴进 `$LAB37_RUN/README.md` 的 §4/§5，写一句你的读法。然后把 `report` 完整终端输出贴回给我（含奖励核验那行）。

## 3 每步自检

| 步骤 | 必看 | 不对就停 |
|---|---|---|
| 2.1 | `git status` 为空、`$LAB37_RUN` 打对 | 有未提交改动：先问 |
| 2.2 | 5 个 sha + 热启动 sha + 两项奖励（w 4.0） | `缺数据`：不要自己重跑 LAB27 |
| 2.3 | `权重 4.00`、两项都在、无 `error_budget` | 权重还是 1.00 = 跑错脚本（lab36_reward.sh） |
| 2.3 | `Episode_Reward/motion_ee_z_l1` 约为 LAB36 的 4 倍量级（−0.4 上下） | 仍 −0.1 = 权重没生效，查 env.yaml |
| 2.4 | ckpt `model_52998.pt`、25 个目录 | 只到 52997：再跑一次 eval |
| 2.5 | `奖励项核验：PASS`（含 weight 4.0） | FAIL：查 `env.yaml` 的 `rewards.motion_ee_z_l1.weight` |

## 4 判分规则

1. 核协议：`env.yaml` 里 `motion_mpkpe_l1`（1.0 / 20.0）与 `motion_ee_z_l1`（**4.0** / 0.25）、terminations 与 far 相同、3 段 packed、3000 iter × 4096 envs × seed 0、热启动 sha、ckpt sha。
2. 核自检门（w000/w100 完成度 ≥ 0.95、w100 QC@20 ≥ 0.60）：不过就是 (X)。
3. 看 w040 完成度与 QC@20，按 §1 判；配对差（vs LAB36、LAB35、far）只作观察（单训练 seed）。
4. 若完成度回来但 QC@20 掉到 far 以下 → 写进局限（max 项把行为拉保守）；若仍 (C)/(X) → 按 D52 触发「奖励侧精度路线关门」。

## 5 常见问题

- **日志前缀是 `[lab36]`**：正常，训练脚本复用 `scripts/lab36_reward_train.py`；只有 shell 是 lab37。
- **`Episode_Reward/motion_ee_z_l1` 仍是 −0.1**：权重没传进去；查 `lab37_reward.sh` 的 `EEZ_WEIGHT=4.0` 与 `env.yaml`。
- **guard 报「找不到 ckpt」**：train 中断过；原样重跑 train 续训。
- **report 里 eez（LAB36）列全空**：LAB36 的 `eval/eez` 不在了；只影响对照，以 far / eez4 为主并在 README 注明。
- **训练比 1 h 35 慢**：`nvidia-smi` 看并发；单 iter >3 s 异常。

## 6 五个坑

1. **跑成 `lab36_reward.sh`**：权重 1.0，等于重跑 LAB36，白花 1 h 35。只跑 `lab37_reward.sh`。
2. **中途再调权重**：4.0 是预注册唯一改动；再改就作废。
3. **只看完成度、不看 QC@20**：(B) 与 (A) 就靠 QC@20 区分。
4. **把 Episode_Reward 当主尺**：它只是训练信号；主尺是完成度 / QC@20 / TTFB / MPKPE / root。
5. **跨天换 RUN 名**：eval 全部重跑且文档对不上。

## 7 实测（2026-12-02 跑完，判定 X）

| 指标（w040 × 101–110） | far | reward（LAB35） | eez（LAB36） | **eez4（本格）** |
|---|---|---|---|---|
| 完成度 | 0.999 | 0.263 | 0.300 | **0.409** |
| QC@15 / **QC@20** / QC@25 | 0.266 / **0.491** / 0.705 | 0.139 / **0.170** / 0.214 | 0.159 / **0.184** / 0.252 | **0.120 / 0.178 / 0.263** |
| TTFB@20 中位 / 末段存活 | 1.68 s / 19.96 s | 3.19 s / 4.94 s | 3.15 s / 5.86 s | **2.24 s / 8.12 s** |
| MPKPE / root | 20.9 / 20.2 cm | 15.6 / 12.9 cm | 17.9 / 15.6 cm | **21.0 / 18.2 cm** |
| w000（完成度 / QC@20） | 0.999 / 0.998 | 0.999 / 0.998 | 0.999 / 0.998 | **0.999 / 0.686** |
| w100 | 0.999 / 0.844 | 0.999 / 0.962 | 0.999 / 0.981 | **0.108 / 0.037** |
| held-out | 0.109 / 0.055 | 0.097 / 0.042 | 0.108 / 0.078 | **0.103 / 0.073** |

逐种子配对：eez4 − eez **−0.006**（1/10 为正）、eez4 − reward +0.008（8/10）、eez4 − far **−0.313**（0/10）。判定 **(X)**：w100 完成度 0.108 < 0.95、QC@20 0.037 < 0.60。

### 7.1 讲评：为什么 (X)，而不是「主探针变好 = 成功」（四条）

1. **训练期就已经塌了**：Mean episode length 287–322 → **143–159 步**、Mean reward 11.7–13.5 → **4.65–5.31**、`ee_body_pos` 终止 0.67–0.88 → **12.2–12.8/iter**。策略大部分时间在 3 s 内被砍，学不到长视界。
2. **快片段更早顶线**：w100 的 5 个种子全部在 **1.06–2.16 s** 被 `ee_body_pos` 终止（13–16 次 reset/段），诊断是 **left_wrist_yaw_link** 0.244–0.250 m @1.04–2.14 s（LAB36 是 5.7–6.0 s 的 right_wrist_yaw）。权重越大，行为反而更容易在快片段产生 z 尖峰。
3. **精度没换回来**：w040 MPKPE **21.0** / root 18.2（LAB36 17.9 / 15.6、far 20.9 / 20.2），w000 QC@20 0.998 → **0.686**。强 ee-z 惩罚把策略推回 far 的追踪质量，却没换来 QC。
4. **w040 的 0.409 / 8.12 s 是幸存者偏差**：活下来的段更少、每段更长，整段 QC@20 仍 0.178。自检门就是为这种情况设的——(X) 优先于「主探针看起来变好」。

### 7.2 这一格留下的东西

- **奖励侧精度路线关门**（D53）：LAB34 硬终止 (X) → LAB35 平均奖励 (X) → LAB36 平均+max (C) → LAB37 权重定标 (X)；四次尝试、四种机制，没有一次能在冻结终止线下同时拿到完成度与 QC@20。
- **一条通用教训**：奖励量级不是单调杠杆。把某一项乘 4 会改变训练动力学（episode 长度、终止分布、回报总量），不是「更用力地推同一方向」；上线前必须先看训练曲线（episode length / 各项终止 / Mean reward），再看主探针。
- **far 锁定为交付基线**：完成度 0.999、QC@20 0.491、TTFB@20 1.68 s、MPKPE 20.9 / root 20.2 cm。
- **下一枪 LAB38**（D53 决定 3）：far 的第二训练 seed（seed 1），同数据 / 同协议 / 同 25 次评估，验证 0.999 / 0.491 是否可复现；判据 \|ΔQC@20\| ≤ 0.10 → (A)、≤ 0.15 → (B)、否则 (C)、自检门不过 → (X)；成本 ≈2 h。之后转交付收尾。
## 8 「做完了」的判定标准

1. `$LAB37_RUN/lab37_quality.md` 有四臂主表、训练窗 / held-out、逐种子、判定（标签 + 理由）。
2. `report` 首行奖励核验 **PASS**（含 weight 4.0）。
3. `$LAB37_RUN/README.md` 已贴主表与判定。
4. 你把 `report` 完整输出贴回，并回答预测题（`docs/learning/LAB37-prediction.md`）。
5. 没有手改 `lab37_quality.json` / `metrics.csv` / `env.yaml`。

五项齐了才算跑完；我按 §4 判分、出 D53、同步文档并 push。
