# LAB36 奖励对齐终止：给奖励加上「4 末端 |z 误差| 最大值」

> 归属：方法侧第四格（奖励）。零新数据、一臂训练（≈1 h 35）+ 25 次评估（≈20 min）。上一格 LAB35 证明「平均型 MPKPE 奖励」能把首段精度抬起来（QC@20 0.492 → 0.687，10/10），但每条 rollout 在 4.7–5.4 s 被 `ee_body_pos` 终止（判定 X，D51）。这一格只做一件事：**让奖励与终止看同一个量**——把「4 个末端里最大的 |z 误差|」也写进奖励。

## 0 这一格要回答什么

### 0.1 已知（LAB33 / LAB34 / LAB35，D49 / D50 / D51）

- 同一批 20 s rollout、两把尺子：完成度（只被 z ±0.25 m 终止）0.999，**QC@20 只有 0.589（near）/ 0.491（far）**。
- 把主尺做成**硬终止**（LAB34）：w040 QC@20 0.491 → 0.055、完成度 0.999 → 0.166，训练窗 w100 直接崩（0.109 / 0.031）→ 硬终止这条线**关门**（D50）。
- 把主尺做成**奖励**（LAB35，`motion_mpkpe_l1 = −mpkpe_cm/20`，weight 1.0）：**首段** QC@20 **0.687 vs far 0.492（+0.195，sd 0.066、se 0.021、t 9.3，10/10 为正）**，MPKPE 20.9 → **15.6**、root 20.2 → **12.9**；但每条 rollout 在 **4.7–5.4 s 被 `ee_body_pos` 终止**，整段完成度 **0.263**、QC@20 0.170。
- 诊断（`scripts/lab35_diag_ee.py`，种子 101–105）：reward 臂最大 |z 误差| 全部落在 **right_wrist_yaw_link = 0.243 / 0.260 / 0.251 / 0.247 / 0.250 m**（阈值 0.25），far 同窗口只有 0.146–0.165 m（左踝）。
- 机制一句话：**奖励罚「14 个 body 的平均 MPKPE」，终止看「4 个末端里最大的 z 误差」** —— 平均项允许误差摊到单个肢体，于是平均在降、单肢体顶线（mean vs max 错配，D51）。

### 0.2 这一格的问题

在 LAB35 的奖励上再加一项 `motion_ee_z_l1 = −max_{4 ee}(|z_err|) / 0.25`（weight 1.0），**其余全同 LAB35**：w040 的完成度能不能从 0.263 回到 ≥0.90，同时 QC@20 仍显著高于 far 的 0.491？

### 0.3 做法（单因素）

只训一臂 `eez`，除「多一个奖励项」外与 LAB35 的 reward 臂逐项相同：

| 项 | far（基线，已有） | reward（LAB35，已有） | eez（本格） |
|---|---|---|---|
| 数据 | fight1 S3 0–20 s + dance1 0–20 s + dance1 100–120 s（3 段 / 2999 帧） | 相同 | **相同** |
| 训练 | 3000 iter × 4096 envs × seed 0，热启动 `scratch/model_49999.pt`，终点 52998 | 相同 | **相同** |
| 终止项 | time_out / motion_end / anchor_pos / anchor_ori / ee_body_pos | 相同 | **相同（不加 error_budget）** |
| 奖励 | 9 项 | 多一项 `motion_mpkpe_l1` | **再多一项 `motion_ee_z_l1`** |
| 评估 | w040 × 101–110、w000/w100 × 101–105、held-out × 101–105 | 相同 | **相同** |
| 主尺 | 完成度 + QC@20 + TTFB@20（D49 / D51） | 相同 | **相同** |

新奖励项（`scripts/lab36_ee_z_reward.py`）：

- **量**：`z_err = |body_pos_relative_w[:, idx, -1] − robot_body_pos_w[:, idx, -1]|`，`idx` = 左右踝 + 左右腕四个末端 —— **与 `ee_body_pos` 终止项同一表达式、同一批 body**（`config/g1/env_cfgs.py`）。
- **形**：`r = −max_{4 ee}(|z_err|) / 0.25`，weight **+1.0** → 0 m 给 0、0.125 m 给 −0.5、0.25 m 给 −1.0（恰好等于终止阈值）。
- **不加**终止项、不改 commands / observations / events → 与 LAB35 的 `env.yaml` 只允许差 `rewards.motion_ee_z_l1` 这一段（report 会核验）。

### 0.4 为什么不调权重、不改别的

D51 已预注册两项都是 weight 1.0；这一格是**单因素、可判分**的「对齐」验证：mean 项和 max 项各 1.0，谁也不要压过谁。若仍 (C)，下一枪才讨论「只罚超预算的 hinge」「max 项放大」「逐肢体分权」等形状问题。

## 1 预注册判据（先写死，跑完不许改）

主探针 w040 × 种子 101–110，按 **(X) → (A) → (B) → (C)** 的顺序判：

| 标签 | 条件 | 读法 |
|---|---|---|
| **(X)** | 训练窗自检门不过：w000 / w100 的**完成度** < 0.95，或 w100 的 **QC@20 < 0.60**；或主探针完成度 < 0.30 | 奖励把策略带崩 / 没学会训练窗；先查 env.yaml 与奖励量级 |
| **(A)** | 完成度 ≥ 0.90 且 QC@20 ≥ 0.60 | 对齐成功：既不被 ee 线砍，精度也抬起来了 |
| **(B)** | 完成度 ≥ 0.90 且 QC@20 < 0.60 | 保住了完成度，精度没抬起来（max 项把行为拉回保守） |
| **(C)** | 完成度 0.30–0.90 | 只解决一半：ee 线还在砍，或砍得更早 |

基线与参照（已测得，不需重跑）：far w040 完成度 **0.999**、QC@20 **0.491**、TTFB@20 中位 1.68 s、MPKPE 20.9 / root 20.2；LAB35 reward w040 完成度 **0.263**、QC@20 **0.170**、首段 QC@20 **0.687**（4.94 s）、MPKPE 15.6 / root 12.9。

自检门参照（far 自己同一批 5 种子）：w000 完成度 **0.999** / QC@20 **0.998**、w100 完成度 **0.999** / QC@20 **0.844**；LAB35 reward 是 0.999 / 0.998 与 0.999 / 0.962。w100 的 QC 门槛仍取 0.60（far 自己就过不了 0.95）。

## 2 步骤（照抄，编号写死）

> 都在项目根目录 `~/embodiedAI/supermimic-replica/ai-ws/supermimic-dsh` 下执行。GPU 6 GB，训练期间**不要**同时跑别的 GPU 任务。RUN 写死为 `runs/20261201-003-lab36-eez`（若跨天开跑，只许改日期编号，别改别的）。

### 2.1 进目录、定 RUN（30 秒）

```bash
cd ~/embodiedAI/supermimic-replica/ai-ws/supermimic-dsh
git log --oneline -1
git status --porcelain
export LAB36_RUN=runs/20261201-003-lab36-eez
echo "$LAB36_RUN"
```

预期：`git log` 顶部是 LAB36 工具那条提交；`git status` 为空；`echo` 打出 `runs/20261201-003-lab36-eez`。

### 2.2 build（10 秒，不占 GPU）

```bash
bash scripts/lab36_reward.sh build
```

预期：打印 5 个数据的 sha（fight1 S3 0–20 s、dance1 0/40/100 s 窗口、held-out fight1 120–140 s）、热启动 `scratch/model_49999.pt` 的 sha，以及 `奖励项：mpkpe_l1 = -mpkpe_cm/20.0（w 1.0）+ ee_z_l1 = -max_ee|z_err|/0.25 m（w 1.0）`；`$LAB36_RUN/README.md` 已生成。任何一条 `缺数据` 都先停下报告。

### 2.3 train（≈1 h 35，可中断）

```bash
bash scripts/lab36_reward.sh train
```

- 前台跑、约 1 h 35（LAB31 far 1 h 34–35、LAB35 1 h 34；单 iter ≈1.9 s）；断了就**原样重跑同一条**（`--resume` 从最新 ckpt 续）。
- 开跑前几行必须看到：
  - `[lab36] 新增奖励项 motion_ee_z_l1：r = -max_{4 ee}(|z_err|) / 0.250 m，权重 1.00`
  - `[lab36] 奖励项：[... 'motion_ee_z_l1', 'motion_mpkpe_l1' ...]`（两个都在）
  - `[lab36] 终止项：[...]` 里**没有** `error_budget`。
- 训练中自检：`grep -E "Episode_Reward/motion_(mpkpe_l1|ee_z_l1)|Mean reward|Mean episode length" $LAB36_RUN/train.log | tail`。两项都应逐 iter 有值（ee_z_l1 是负数，量级 −0.03 到 −0.5 之间）。

### 2.4 eval（25 次，≈20 min，占 GPU）

```bash
bash scripts/lab36_reward.sh eval
```

预期：ckpt 必须是 `model_52998.pt`（脚本检查 iter ≥ 52998 并打印 sha）；依次 w040 × 101–110、w000 × 101–105、w100 × 101–105、held-out × 101–105；重复执行会 skip 已有 `summary.json`。

### 2.5 report（<1 min）

```bash
bash scripts/lab36_reward.sh report
```

预期：先打印 **奖励项核验：PASS — motion_mpkpe_l1 weight 1.0 / scale_cm 20.0；motion_ee_z_l1 weight 1.0 / scale_m 0.25；terminations 无 error_budget**（FAIL 就别判分），再打印三臂主表（far / reward / eez）、训练窗 / held-out 表、逐种子 QC@20 表与判定 `(A)/(B)/(C)/(X)`；产物 `$LAB36_RUN/lab36_quality.md|json|png`。

### 2.6 填 README 并交回（5 min）

把 `$LAB36_RUN/lab36_quality.md` 的 **§1 主表 + §4 判定**贴进 `$LAB36_RUN/README.md` 的 §4/§5，§5 写一句你的读法（例如「进程在 19.9 s 不再被砍，QC 仍高于 far」）。然后把 `report` 的完整终端输出贴回给我（含奖励核验那行）。

## 3 每步自检（出问题先查这张表）

| 步骤 | 必看 | 不对就停 |
|---|---|---|
| 2.1 | `git status` 为空、`$LAB36_RUN` 打对 | 有未提交改动：先问，不要 `git checkout` |
| 2.2 | 5 个数据 sha + 热启动 sha + 两项奖励行 | `缺数据` / `缺热启动`：不要自己重跑 LAB27，先报告 |
| 2.3 | `[lab36] 奖励项` 里两个都在、`终止项` 无 `error_budget` | 少一项或出现 error_budget：立刻停，别等 1 h 35 |
| 2.3 | `Episode_Reward/motion_ee_z_l1` 有值且为负 | 没值 = 没挂上（跑错脚本或旧 env.yaml 残留） |
| 2.4 | ckpt = `model_52998.pt`、25 个目录 | 只到 52997 / 少目录：再跑一次 eval |
| 2.5 | `奖励项核验：PASS`、末段存活明显 > 4.94 s | FAIL / 仍 4.9 s：先看 env.yaml，别手改 |
| 2.5 | `lab36_quality.md` 有 §1 主表与 §4 判定 | 没有：看终端报错，别手改 json |

## 4 判分规则（我判分时按这个顺序）

1. 核协议：`env.yaml` 同时含 `motion_mpkpe_l1`（1.0 / scale_cm 20.0）与 `motion_ee_z_l1`（1.0 / scale_m 0.25）、`terminations` 与 far 相同、`motion_file` 指向 3 段 packed、3000 iter × 4096 envs × seed 0、热启动 sha、ckpt sha。
2. 核自检门（w000 / w100 完成度 ≥ 0.95，且 w100 QC@20 ≥ 0.60）：不过就是 (X)，不进入 (A)/(B)/(C)。
3. 看 w040 的完成度与 QC@20，按 §1 表判；配对差（vs reward、vs far）只作观察（单训练 seed）。
4. 最后看分解：MPKPE / root 是否仍优于 far、TTFB 是否变长、末段存活是否回到 19.9 s；若完成度回来了但 QC@20 掉到 far 以下，要写进局限（max 项把行为拉保守）。

## 5 常见问题排查

- **训练启动报 `IndexError: list index out of range` 或 `KeyError`**：`ee_z_max_l1` 用 `cmd.cfg.body_names.index(...)` 找四个末端；若任务配置换了 body 列表会炸。在本机应是 G1 tracking 任务，不该出现；出现就把完整 traceback 贴回。
- **`Episode_Reward/motion_ee_z_l1` 一直是 0**：说明 max |z 误差| 一直是 0（不可能）或奖励项没进统计；先查 `[lab36] 奖励项` 那行与 `env.yaml`。
- **训练比 1 h 35 慢很多**：`nvidia-smi` 看是否有别的任务；4096 envs 单 iter >3 s 即异常。
- **eval 报 `ee_body_pos` 终止**：正常，与 far 相同的既有终止项；看 `summary.json` 的完成度与 report 主表对不对得上。
- **report 说「本臂还没有 w040 rollout」**：eval 没跑或 `LAB36_RUN` 指错目录；`ls $LAB36_RUN/eval/eez/w040` 应有 seed101–110。
- **report 的三臂表里 reward 列全空**：LAB35 的 `eval/reward` 不在（被清理过）；只影响对照，不影响本格判分，但要在报告里注明。

## 6 五个坑（这一格最容易踩的）

1. **跑成 LAB35 的脚本**（`lab35_reward.sh`）：只挂 mpkpe 项，等于重跑上一格，白花 1 h 35。只跑 `scripts/lab36_reward.sh`。
2. **中途调两个权重**：D51 预注册都是 1.0；调了就不叫单因素，判分作废。
3. **只看完成度、不看 QC@20**：完成度回来但 QC@20 掉到 0.49 以下 = max 项把行为拉保守，那是 (B) 不是 (A)。
4. **把 `Episode_Reward/motion_ee_z_l1` 当主尺**：它只是逐 env、每步、乘了权重的奖励；主尺永远是完成度 / QC@20 / TTFB@20 / MPKPE / root。
5. **跨天重跑换了 RUN 名**：eval 全部重跑（多 20 min）且文档对不上。别换。

## 7 实测（2026-12-02 跑完，判定 C）

| 指标（w040 × 101–110） | far 基线 | LAB35 reward | **LAB36 eez** |
|---|---|---|---|
| 完成度 | 0.999 | 0.263 | **0.300** |
| QC@15 / **QC@20** / QC@25 | 0.266 / **0.491** / 0.705 | 0.139 / **0.170** / 0.214 | **0.159 / 0.184 / 0.252** |
| TTFB@20 中位 | 1.68 s | 3.19 s | **3.15 s** |
| 末段存活 | 19.96 s | 4.94 s | **5.86 s** |
| MPKPE / root | 20.9 / 20.2 cm | 15.6 / 12.9 cm | **17.9 / 15.6 cm** |
| 训练窗 w000（完成度 / QC@20） | 0.999 / 0.998 | 0.999 / 0.998 | **0.999 / 0.998** |
| 训练窗 w100 | 0.999 / 0.844 | 0.999 / 0.962 | **0.999 / 0.981** |
| held-out fight1 120–140 s | 0.109 / 0.055 | 0.097 / 0.042 | **0.108 / 0.078** |

逐种子配对：eez − reward **+0.014**（8/10 为正）、eez − far **−0.307**（0/10）。判定 **(C)**：完成度 0.300 落在 0.30–0.90。

### 7.1 讲评：为什么是 (C)（四条）

1. **奖励起作用了，但只在「平均」上**。关掉 ee 终止跑 8 s（`scripts/lab36_diag_zspike.py`，3 臂 × 种子 101–103）：eez 的均值 max|z| 0.107–0.130 → **0.090–0.098**（−25%），首次越界 4.62–4.70 s → **5.68–6.00 s**；于是完成度 +0.037、末段存活 +0.92 s。
2. **越界是尖峰，不是漂移**：峰值 0.33–0.39 m（reward 0.41–0.68、far 0.148–0.155），只看 1–2 帧；越界后立刻 reset（seed101 reset_steps [297, 597, 897]、全是 `ee_body_pos`、0 跌倒）。尖峰压在参考最快帧 frame 291（t=5.82 s、13.67 rad/s）。
3. **为什么压不住**：训练末期 `Episode_Reward/motion_ee_z_l1 = −0.107` vs `motion_mpkpe_l1 = −0.428`、总回报 ≈11.7–13.5 → 该项只占 ≈1%、梯度小 4 倍；尖峰 1–2 步且恰好是 episode 截断处，**惩罚落在终止那一刻**，对回报贡献 <0.001，学不到提前收住。
4. **三个点连成线**：LAB34 硬终止 (X) → LAB35 平均奖励 (X) → LAB36 平均 + max 奖励 (C)；每次修 ≈+1 s、+0.04 完成度，离 far 的 0.999 / 0.491 仍差一个量级。far 仍是「完成度 × 精度」最佳折中。

### 7.2 这一格留下的东西

- **可复用的诊断**：`scripts/lab36_diag_zspike.py`（关掉 ee 终止、8 s、逐帧 4 末端 max|z|）——一条命令区分「持续漂移」与「尖峰」，以后所有 z 线相关问题都先跑它。
- **一条通用教训**：奖励与终止不仅要对齐「统计量」（mean vs max），还要对齐「时间结构」；把终止项搬到奖励里，若它是瞬时事件，逐 step 平均会把惩罚稀释到 1% 以下。
- **下一枪 LAB37**（D52 决定 2）：同形状、只把 `motion_ee_z_l1` 权重 1.0 → **4.0**（按两项量级比 0.428 : 0.107 ≈ 4 定标），判据同本格；若仍 (C)/(X) → 奖励侧精度路线关门（D52 决定 3）。
## 8 「做完了」的判定标准

1. `$LAB36_RUN/lab36_quality.md` 有 §1 主表（far / reward / eez 三行）、§2 训练窗 / held-out、§3 逐种子、§4 判定（标签 + 一句理由）。
2. `report` 首行奖励核验是 **PASS**（两个奖励项与终止项都对）。
3. `$LAB36_RUN/README.md` 的 §4/§5 已贴主表与判定。
4. 你把 `report` 的完整输出贴回给我，并回答预测题（`docs/learning/LAB36-prediction.md`）。
5. 没有手改 `lab36_quality.json` / `metrics.csv` / `env.yaml`。

五项齐了才算跑完；我按 §4 判分、出 D52、同步八处文档并 push。
