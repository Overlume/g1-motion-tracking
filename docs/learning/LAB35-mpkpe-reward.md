# LAB35 奖励侧精度：把评估主尺写进奖励（r = −mpkpe_cm/20）

> 归属：方法侧第三格（奖励）。零新数据、一臂训练（≈1 h 35）+ 25 次评估（≈20 min）。上一格 LAB34 把主尺做成硬终止，判定 (X)、硬终止线关门（D50）；这一格换到奖励侧，**只加一项奖励，不改终止**。

## 0 这一格要回答什么

### 0.1 已知（LAB33 / LAB34，D49 / D50）

- 同一批 20 s rollout，用两种尺子量：完成度（只被 z ±0.25 m 终止）0.999，**QC@20 只有 0.589（near）/ 0.491（far）**；TTFB@20 中位 1.7–2.2 s 就首次越界。
- 把同一把尺做成训练期**硬终止**（mpkpe 或 root >20 cm 连续 0.5 s）：w040 QC@20 0.491 → **0.055**、完成度 0.999 → **0.166**（10/10 更差）；训练窗 w000 0.999 / QC@20 0.924，但 w100 **0.109 / 0.031**。
- 机制：far 基线自己在**快片段**（w100，关节速度 11.6 rad/s）上就有 **14.3% 步数 >20 cm**（w000 为 0、最大 19.46 cm），硬终止把 episode 平均砍到 1.17–1.92 s → 策略只学会「不会被砍的那一段」= **starvation**。离线虚拟屏显示 30 cm / 1.0 s 仍把 w040 砍到 5.2 s → **硬终止这条线关门**。
- 奖励侧现状：现有运动奖励里唯一带全局位置的项是 `motion_global_root_pos`（weight 0.5，核 `0.5·exp(-d²/0.09)`），0 → 20 cm 只掉 **0.18** 单位；far 在 w040 上 MPKPE 20.2 cm 里 **r_mpkpe 只有 5.2**（≈75% 是全局漂移没被奖励看见）。

### 0.2 这一格的问题

把 MPKPE（cm）**线性**写进奖励——`r = −mpkpe_cm / 20`，权重 1.0，其余全部同 LAB31 far——**同样的数据、同样的迭代数、同样的种子**，w040 的 QC@20 能不能从 far 的 0.491 抬起来？代价是什么（完成度、MPKPE、训练窗自检）？

### 0.3 做法（单因素）

只训一臂 `reward`，除「多一个奖励项」外与 LAB31 far 逐项相同：

| 项 | far（基线，已有） | reward（本格） |
|---|---|---|
| 数据 | fight1 S3 0–20 s + dance1 0–20 s + dance1 100–120 s（3 段 / 2999 帧） | **完全相同** |
| 训练 | 3000 iter × 4096 envs × seed 0，热启动 `scratch/model_49999.pt`，终点 52998 | **完全相同** |
| 终止项 | time_out / motion_end / anchor_pos / anchor_ori / ee_body_pos | **完全相同（不加 error_budget）** |
| 奖励 | 9 项（见下） | **多一项 `motion_mpkpe_l1`** |
| 评估 | w040 × 101–110、w000/w100 × 101–105、held-out × 101–105 | **完全相同** |
| 主尺 | QC@20 + TTFB@20（D49） | **完全相同** |

新奖励项（`scripts/lab35_mpkpe_reward.py`）：

- **量**：`mpkpe_cm = compute_mpkpe(command) × 100`（14 个 body 世界坐标平均位置误差，含全局漂移；与 `eval_tracking.py` 的 `mpkpe_cm` 同一个函数）。
- **形**：`r = −mpkpe_cm / 20`，weight **+1.0** → 0 cm 给 0、10 cm 给 −0.5、20 cm 给 −1.0（= far 的 w040 约 −1.05）。与现有运动项（0–1 量级）同量级；**权重 1.0 是 D50 预注册值，不许调**。
- **不加**终止项、不改 commands / observations / events → 与 far 的 `env.yaml` 只允许差 `rewards.motion_mpkpe_l1` 这一段（report 会核验）。

far 的 9 项奖励（`repos/mjlab_research/src/mjlab/tasks/tracking/tracking_env_cfg.py:210-262`，本格不改）：`motion_global_root_pos` 0.5 / `motion_global_root_ori` 0.5 / `motion_body_pos` 1.0 / `motion_body_ori` 1.0 / `motion_body_lin_vel` 1.0 / `motion_body_ang_vel` 1.0 / `action_rate_l2` −0.1 / `joint_limit` −10 / `self_collisions` −10。

### 0.4 为什么不先调权重 / 不改奖励形状

D50 已经预注册了权重 1.0；本格是**单因素、可判分**的第一枪：先看「线性 MPKPE 奖励」这一形状能不能动 QC@20。若 (C)，下一步才讨论形状（平方 / hinge / 只罚超预算）或权重扫描，且仍然一次只改一个因素。

## 1 预注册判据（先写死，跑完不许改）

主探针 w040 × 种子 101–110，按 **(X) → (A) → (B) → (C)** 的顺序判：

| 标签 | 条件 | 读法 |
|---|---|---|
| **(X)** | 训练窗自检门不过：w000 / w100 的**完成度** < 0.95，或 w100 的 **QC@20 < 0.60**；或主探针完成度 < 0.30 | 策略被奖励带崩了；先查 env.yaml 是否真挂上、奖励量级是否过大 |
| **(A)** | QC@20 ≥ 0.75 且完成度 ≥ 0.90 | 奖励有效：精度抬起来且没牺牲「跑完」 |
| **(B)** | QC@20 0.60–0.75，或完成度 0.60–0.90 | 部分有效或付了代价：看 MPKPE / root 分解 |
| **(C)** | QC@20 ≤ 0.60 | 奖励不够：下一枪再议形状（不加数据、不动终止） |

基线与参照（D49/D50，已测得，不需重跑）：far w040 完成度 **0.999**、QC@20 **0.491**（0.44–0.53）、TTFB@20 中位 1.68 s、MPKPE 20.9 / root 20.2；near 0.589；LAB34 budget 0.055。

自检门的参照是 far 自己（同一批 5 种子 rollout）：w000 完成度 **0.999** / QC@20 **0.998**、w100 完成度 **0.999** / QC@20 **0.844**、held-out 0.109 / 0.055。**w100 的 QC 门槛不能写 0.95——far 基线自己就过不了**；本格取 0.60（掉到 0.60 以下才算训练窗精度崩了），完成度门槛保持 0.95。

## 2 步骤（照抄，编号写死）

> 都在项目根目录 `~/embodiedAI/supermimic-replica/ai-ws/supermimic-dsh` 下执行。GPU 6 GB，训练期间**不要**同时跑别的 GPU 任务。RUN 写死为 `runs/20261201-002-lab35-reward`（若跨天跑，只许改日期编号，别改别的）。

### 2.1 进目录、定 RUN（30 秒）

```bash
cd ~/embodiedAI/supermimic-replica/ai-ws/supermimic-dsh
git log --oneline -1
git status --porcelain
export LAB35_RUN=runs/20261201-002-lab35-reward
echo "$LAB35_RUN"
```

预期：`git log` 顶部是 LAB35 工具那条提交；`git status` 为空；`echo` 打出 `runs/20261201-002-lab35-reward`。

### 2.2 build（10 秒，不占 GPU）

```bash
bash scripts/lab35_reward.sh build
```

预期：打印 5 个数据的 sha（fight1 S3 0–20 s、dance1 0/100/40 s 窗口、held-out fight1 120–140 s）、热启动 `scratch/model_49999.pt` 的 sha，以及 `奖励项：r = -mpkpe_cm / 20，weight 1.0（终止项不加）`；`$LAB35_RUN/README.md` 已生成。任何一条 `缺数据` 都先停下——那是 LAB27/31 的产物，不该现在缺。

### 2.3 train（≈1 h 35，可中断）

```bash
bash scripts/lab35_reward.sh train
```

- 前台跑、约 1 h 35；断了就**原样重跑同一条**（`--resume` 从最新 ckpt 续，日志追加到 `$LAB35_RUN/train.log`）。
- 开跑前几行必须看到：`[lab35] 新增奖励项 motion_mpkpe_l1：r = -mpkpe_cm / 20.0，权重 1.00（0 cm -> 0，10 cm -> -0.50，20 cm -> -1.00）`、`[lab35] 奖励项：[... 'motion_mpkpe_l1' ...]`、`[lab35] 终止项：` 里**没有** `error_budget`。
- 训练中自检（另开一个终端，或训练结束后看）：`grep -E "Mean reward|Mean episode length|Rewards/motion_mpkpe_l1" $LAB35_RUN/train.log | tail`。
- 预估：3000 iter × 4096 envs，LAB31 far 是 **1 h 34–35 min**，单 iter ≈1.9 s。

### 2.4 eval（25 次，≈20 min，占 GPU）

```bash
bash scripts/lab35_reward.sh eval
```

预期：ckpt 必须是 `model_52998.pt`（脚本会检查 iter ≥ 52998 并打印 sha）；依次跑 w040 × 101–110、w000 × 101–105、w100 × 101–105、held-out × 101–105；每条打印 `w040/seed101` 这样的一行；重复执行会 skip 已有 `summary.json`。

### 2.5 report（<1 min）

```bash
bash scripts/lab35_reward.sh report
```

预期：先打印 **奖励项核验：PASS — weight=1.0 scale_cm=20.0**（FAIL 就别判分，先查 `env.yaml`），再打印主表（far vs reward）、训练窗/held-out 表、逐种子 QC@20 表与判定 `(A)/(B)/(C)/(X)`；产物 `$LAB35_RUN/lab35_quality.md|json|png`。

### 2.6 填 README 并交回（5 min）

把 `$LAB35_RUN/lab35_quality.md` 的 **§1 主表 + §4 判定**贴进 `$LAB35_RUN/README.md` 的 §4/§5，并在 §5 写一句你的读法（哪怕只是「奖励项 PASS，判定 (B)」）。然后把 `report` 的完整终端输出贴回给我（含奖励核验那行）。

## 3 每步自检（出问题先查这张表）

| 步骤 | 必看 | 不对就停 |
|---|---|---|
| 2.1 | `git status` 为空、`$LAB35_RUN` 打对 | 有未提交改动：先问，不要 `git checkout` |
| 2.2 | 5 个数据 sha + 热启动 sha + 奖励行 | `缺数据` / `缺热启动`：不要自己重跑 LAB27，先报告 |
| 2.3 | `[lab35] 奖励项` 行、`终止项` 无 `error_budget` | 奖励项没挂上：立刻停，别等 1 h 35 |
| 2.3 | 训练结束 `Episode_Termination/` 里**不应**出现 `error_budget` | 出现 = 跑错脚本（跑到 LAB34 的 train） |
| 2.4 | ckpt = `model_52998.pt`、25 个目录 | 只到 52997 / 少目录：再跑一次 eval |
| 2.5 | `奖励项核验：PASS` | FAIL：查 `env.yaml` 的 `rewards.motion_mpkpe_l1` |
| 2.5 | `$LAB35_RUN/lab35_quality.md` 有 §1 主表与 §4 判定 | 没有：先看终端报错，别手改 json |

## 4 判分规则（我判分时按这个顺序）

1. 先核协议：`env.yaml` 的 `rewards.motion_mpkpe_l1`（weight 1.0、scale_cm 20.0）、`terminations` 与 far 相同、`motion_file` 指向 motion_packed（3 段）、训练 3000 iter × 4096 envs × seed 0、热启动 sha、ckpt sha。
2. 再核自检门（w000 / w100 的完成度 ≥ 0.95，且 w100 的 QC@20 ≥ 0.60）：不过就是 (X)，不进入 (A)/(B)/(C)。参考 far 自身：w000 0.998、w100 0.844。
3. 然后看 w040 的 QC@20 与完成度，按 §1 表判；**配对差只作观察**（单训练 seed）。
4. 最后看 MPKPE / root 分解与 TTFB：QC 涨了但 TTFB 没动 = 策略更常在预算内（好）；QC 涨了而 MPKPE 也涨 = 靠「少走路」换的（要写进局限）。

## 5 常见问题排查

- **训练启动就报 `KeyError: 'motion_mpkpe_l1'` / `compute_mpkpe` 不存在**：确认 `scripts/lab35_reward_train.py` 是从项目根目录跑的（相对 import），且 `repos/mjlab_research/src` 的 `.pth` 生效（`environment/.venv/bin/python -c "import mjlab, mjlab.tasks.tracking.mdp.metrics"`）。
- **奖励项打印了但 env.yaml 里没有**：说明 env.yaml 是上一次 run 的残留；删掉 `$LAB35_RUN/arms/reward/logs` 重跑（只删这个 run 的）。
- **训练比 1 h 35 慢很多**：检查有没有别的 GPU 任务（`nvidia-smi`）；4096 envs 时单 iter >3 s 就是异常。
- **eval 报 `ee_body_pos` 之类终止**：正常，那是与 far 相同的原有终止项；把 `summary.json` 的完成度与 report 的主表对上即可。
- **report 说「w040 只有 N 个种子」**：eval 没跑完，重跑 eval（会 skip 已完成的）。
- **report 里 reward 全 0/-**：检查 `eval/reward/w040/seed101/metrics.csv` 是否存在；不存在 = eval 没跑或跑错 ARM。

## 6 五个坑（这一格最容易踩的）

1. **把 LAB34 的 `lab34_budget.sh` 当成本脚本跑**：它会挂 `error_budget` 终止项，结论全废。只跑 `scripts/lab35_reward.sh`。
2. **中途调权重**：D50 预注册 1.0；调了就不叫单因素，判分作废。
3. **只核 w040、不看自检门**：本格最容易的失败形态是「w040 涨一点、w100 崩」——(X) 优先于 (A)/(B)/(C)。
4. **把 `Rewards/motion_mpkpe_l1` 的绝对值当主尺**：它只是奖励（乘了权重、逐 env、每步），主尺永远是 QC@20 / TTFB@20 / 完成度 / MPKPE / root。
5. **跨天重跑换了 RUN 名**：eval 会全部重跑（多花 20 min），且 README 与文档对不上。别换。

## 7 实测（2026-12-01 跑完，判定 X）

| 指标（w040 × 101–110） | far 基线 | reward（本格） |
|---|---|---|
| 完成度 | 0.999 | **0.263** |
| QC@15 / **QC@20** / QC@25 | 0.266 / **0.491** / 0.705 | 0.139 / **0.170** / 0.214 |
| TTFB@20 中位 | 1.68 s | 3.19 s |
| MPKPE / root | 20.9 / 20.2 cm | **15.6 / 12.9 cm** |
| 训练窗 w000（完成度 / QC@20） | 0.999 / 0.998 | **0.999 / 0.998** |
| 训练窗 w100 | 0.999 / 0.844 | **0.999 / 0.962** |
| held-out fight1 120–140 s | 0.109 / 0.055 | 0.097 / 0.042 |
| 首段 QC@20（终止前） | 0.492（19.96 s） | **0.687（4.94 s）** |

逐种子配对 Δ QC@20 = **−0.321**（0/10 为正），逐种子完成度 0.236–0.280（0/10 ≥0.90）。判定 **(X)**：主探针完成度 0.263 < 0.30。

### 7.1 讲评：为什么会这样（四条）

1. **奖励的方向是对的**。首段（被终止前那 4.9 s）QC@20 0.687 vs far 0.492，配对 +0.195（sd 0.066、se 0.021、t 9.3，10/10 为正）；MPKPE 20.9 → 15.6、root 20.2 → 12.9。这条线第一次出现「完成度之外」的精度提升。
2. **失败不在学习，而在「平均 vs 最大」**。奖励罚的是 14 个 body 的**平均** MPKPE，终止看的是 4 个末端里**最大**的 z 误差（阈值 0.25 m）。平均项允许误差摊到单个肢体：诊断脚本（`scripts/lab35_diag_ee.py`，种子 101–105）显示 reward 臂最大 \|z 误差\| 全部落在 **right_wrist_yaw_link**（0.243 / 0.260 / 0.251 / 0.247 / 0.250 m @ 4.6–5.4 s），far 同窗口只有 0.146–0.165 m（左踝）→ 10/10 种子、5/5 诊断种子都是同一肢体同一时刻，系统性可复现。
3. **整段 QC 被 reset 稀释**。同一批 rollout：整段 QC@20 0.170、首段 0.687。原因是 `track_completion` 只数最远帧（0.263 → 每条 3–4 次 reset），而 QC 的分母是整段 20 s。**引用时必须写口径**（D49 的另一面：QC 与完成度一起报）。
4. **与 LAB34 的 (X) 不是同一种失败**。LAB34 是终止项把 episode 砍到 1–2 s、策略只学会「不会被砍的那一段」（训练 episode 318 → 167 步）；本格训练 episode 297 步、两个训练窗都是 0.999，是奖励把行为**推到**原有终止线上。前者是学习信号被切碎，后者是奖励与终止项错配。

### 7.2 这一格留下的东西

- **可复用的正结果**：`motion_mpkpe_l1` 这一项确实抬精度（首段 +0.195、10/10），后续所有奖励实验都以它为基线项保留（D51 决定 1）。
- **一条通用教训**：别用「平均」指标去训练一个「最大」型终止项下的任务；要么奖励里也放 max/逐肢体项，要么终止项改成平均（前者不需要改冻结协议）。
- **一个诊断工具**：`scripts/lab35_diag_ee.py`（逐末端 z 误差 rollout），5 秒就能定位「到底哪个肢体顶线」。
- **下一枪 LAB36**（D51 决定 2）：在 LAB35 的基础上**加一项** `motion_ee_z_l1 = −max_{4 ee}(|z_err|)/0.25`（weight 1.0），其余全同；判据 (A) 完成度 ≥0.90 且 QC@20 ≥0.60、(B) 完成度 ≥0.90 且 QC@20 <0.60、(C) 完成度 0.30–0.90、(X) 完成度 <0.30 或自检门不过。

## 8 「做完了」的判定标准

1. `$LAB35_RUN/lab35_quality.md` 有 §1 主表、§2 训练窗 / held-out、§3 逐种子、§4 判定，且 §4 有标签与一句理由。
2. `report` 首行奖励核验是 **PASS**（weight 1.0、scale_cm 20.0）。
3. `$LAB35_RUN/README.md` 的 §4/§5 已贴主表与判定。
4. 你把 `report` 的完整输出贴回给我，并回答预测题（`docs/learning/LAB35-prediction.md`）。
5. 没有手改 `lab35_quality.json` / `metrics.csv` / `env.yaml`。

五项齐了，这一格才算跑完；我按 §4 判分、出 D51、同步八处文档并 push。
