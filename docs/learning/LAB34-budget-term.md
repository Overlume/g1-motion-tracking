# LAB34 训练期误差预算终止：把「别被 z 终止」换成「别出 20 cm 预算」

> 归属：方法侧第二格（终止判据）。零新数据、一臂训练（≈1 h 40）+ 25 次评估（≈20 min）。上一格 LAB33 只做了尺子（D49），这一格才动训练。

## 0 这一格要回答什么

### 0.1 已知（LAB33 / D49）

- 同一批 20 s rollout，用两种尺子量：完成度（只被 z ±0.25 m 终止）0.999，**QC@20（mpkpe 与 root_xy 同时 ≤20 cm 的步数占比）只有 0.589（near）/ 0.491（far）**。
- TTFB@20 中位 1.7–2.2 s 就首次越界，之后在 20 cm 带上下反复穿越 → 不是单向慢漂，是「精度不够但没被终止」。
- near 与 far 完成度 Δ = 0.000，QC@20 Δ = **+0.098（10/10）** → 完成度把臂间精度差吞掉了；训练 seed 只有一个，这条只作观察。
- 训练期的终止项只有三类「几何」条件：`anchor_pos`（z ±0.25 m）、`anchor_ori`（0.8）、`ee_body_pos`（z ±0.25 m）。**没有任何一项看跟踪误差**。

### 0.2 这一格的问题

如果训练期的「失败」定义与评估主尺（QC@20）对齐——mpkpe 或 root_xy 越界 0.5 s 就终止——那么**同样的数据、同样的迭代数、同样的种子**，w040 的 QC@20 能不能从 far 的 0.491 抬到 0.75 以上？代价是什么（完成度、MPKPE、训练窗自检）？

### 0.3 做法（单因素）

只训一臂 `budget`，除「多一个终止项」外与 LAB31 far 逐项相同：

| 项 | far（基线，已有） | budget（本格） |
|---|---|---|
| 数据 | fight1 S3 0–20 s + dance1 0–20 s + dance1 100–120 s（3 段 / 2999 帧） | **完全相同** |
| 训练 | 3000 iter × 4096 envs × seed 0，热启动 `scratch/model_49999.pt`，终点 52998 | **完全相同** |
| 终止项 | time_out / motion_end / anchor_pos / anchor_ori / ee_body_pos | **多一项 error_budget** |
| 评估 | w040 × 101–110、w000/w100 × 101–105、held-out × 101–105 | **完全相同** |
| 主尺 | QC@20 + TTFB@20（D49） | **完全相同** |

新终止项（`scripts/lab34_budget_term.py`）：

- **误差**：`mpkpe_cm = compute_mpkpe(command) × 100`（14 个 body 世界坐标平均位置误差，含漂移，与 eval 的 `mpkpe_cm` 同口径）；`root_xy_cm = |参考 pelvis 的 xy − 机器人 pelvis 的 xy| × 100`（与 eval 的 `root_err_cm` 同口径）。
- **触发**：两者**任一** > 20 cm 记为「越界一步」；**连续 25 步**（0.5 s @50 fps）越界 → 终止（`time_out=False`，按失败处理，RSL-RL 不做 bootstrap）。
- **启动豁免**：episode 前 25 步（0.5 s）既不计数也不触发。理由见 0.4。

### 0.4 凭什么现在跑（两个便宜的证据，都已做过）

1. **豁免 0.5 s 是必要的吗？** 用 `scripts/lab34_probe.py`（128 envs、零动作、30 步）量 reset 之后的误差：第 2 步 mpkpe 均值 6.7 cm（p90 8.8、max 12.3），root 均值 4.5 cm；到第 25 步 mpkpe 才到 19.4 cm。**RSI 噪声本身到不了 20 cm，但 0.5 s 后零动作的假策略会到**——所以豁免期取 25 步，既挡掉 reset 噪声，又不掩盖「一开始就跟不上」。
2. **终止项会不会把训练打崩？** 100 iter × 4096 envs 的 pilot（同数据、同热启动）：第 33 iter 的平均 episode 长度 57–76 步，而 far 基线训练前 8 iter 是 20 → 78 步，随后才爬到 300+ 步。**pilot 的早期形态与基线同期同量级**（终止项按设计在早期更常触发，但没有把 episode 压到 50 步地板以下）。pilot 的产物已删，只留这条观察；它只用于确认参数不荒谬，不参与判分。

## 1 预注册判据（先写死，跑完不许改）

主探针 w040 × 种子 101–110，按 **(X) → (A) → (B) → (C)** 的顺序判：

| 标签 | 条件 | 读法 |
|---|---|---|
| **(A)** | QC@20 ≥ 0.75 **且** 完成度 ≥ 0.90 | 修终止有效：主尺抬起来了，且没有以「提前终止」换数字 |
| **(B)** | QC@20 0.60–0.75 **或** 完成度 0.60–0.90 | 部分有效：抬了但没到目标，或精度是用完成度换的 |
| **(C)** | QC@20 ≤ 0.60 | 终止不够：下一枪转奖励侧（奖励里加 mpkpe/root 项或抬精度权重） |
| **(X)** | 训练窗自检（w000 或 w100）QC@20 < 0.95 **或** 完成度 < 0.95；**或** 主探针完成度 < 0.30 | 终止过狠 / 没学会：**单因素**改 1.0 s 或 30 cm 重跑，并在 run README 记录为什么改 |

基线（LAB31 far，同一 25 次评估）：完成度 **0.999**、QC@20 **0.491**、QC@15 0.266、QC@25 0.705、TTFB@20 中位 1.68 s、MPKPE 20.9 cm、root 20.2 cm。

次指标（只读，不判分）：QC@15/25、TTFB 分布、MPKPE/root、held-out fight1 120–140 s、以及「虚拟预算终止」次数——在 eval 的 `metrics.csv` 上重放「连续 25 步越界」的窗口数，作为训练期终止频率的代理（eval 环境里没有新终止项，所以 `fired` 列不会出现 error_budget）。

## 2 步骤（照抄，编号写死）

### 2.1 进目录、定 RUN（30 秒）

```bash
cd ~/embodiedAI/supermimic-replica/ai-ws/supermimic-dsh
RUN=runs/20261201-001-lab34-budget
```

> 如果你是在 2026-11-30 当晚跑，把 RUN 改成 `runs/20261130-003-lab34-budget`（当天已有 001/002）。**目录名写死，不要留尖括号**。下面每条命令都带 `LAB34_RUN="$RUN"`，所以新开终端时要重新 `RUN=...` 一次。

### 2.2 build（10 秒，不占 GPU）

```bash
LAB34_RUN="$RUN" bash scripts/lab34_budget.sh build
```

预期：打印 5 个数据文件的 sha（`data/processed/fight1_s3_000s_20s.npz`、`dance1_000s_20s_gfix.npz`、`dance1_100s_20s_gfix.npz`、`dance1_040s_20s_gfix.npz`、`fight1_s3_120s_20s.npz`）、热启动 sha、以及一行「预算终止：mpkpe > 20 cm 或 root_xy > 20 cm 连续 0.5 s（豁免 0.5 s）」，并在 `$RUN/README.md` 生成待填模板。

自检：这 5 个文件都在（LAB31/32 已生成过），任何一行报「缺数据」就先别往下跑。

### 2.3 train（≈1 h 40，可中断）

```bash
LAB34_RUN="$RUN" bash scripts/lab34_budget.sh train
```

- 命令尾部 `tee $RUN/train.log`，训练结束会打印墙钟与最后一段 `Episode_Termination/*`。
- 中途断了就**重跑同一条**：脚本会从本 run 最新 ckpt 续训到 52998，不会重头。
- 关掉终端也不会丢 ckpt：每 500 iter 落一个 `model_*.pt`。

预期（对照 far 的记录）：

- 启动阶段打印 `[lab34] 新增终止项 error_budget：mpkpe > 20 cm 或 root_xy > 20 cm 连续 0.50 s（25 步）→ 终止；启动豁免 0.50 s`，以及 `[lab34] 终止项：['anchor_ori', 'anchor_pos', 'ee_body_pos', 'error_budget', 'motion_end', 'time_out']`。
- 每个 iter 的 `Episode_Termination/error_budget` 读数：前 20 个 iter 会较高（episode 只有 1–2 s），随训练上升而下降；收敛后主因应是 `motion_end` / `time_out`。
- `Mean episode length` 会往上爬；far 的终值是 309–318 步，但预算臂**可能停在更低的位置**（pilot 前 100 iter 平均 67.1 步，far 同期 94.2 步）。若终值明显低于 250 步，说明终止项在长期切 episode——这不是 bug，是要在 README 第 4 节记下的现象（它会影响「完成度」的可达上限）。
- 单 iter ≈1.9 s，3000 iter ≈1 h 35–1 h 45。

### 2.4 eval（25 次，≈20 min，占 GPU）

```bash
LAB34_RUN="$RUN" bash scripts/lab34_budget.sh eval
```

预期：先打印 ckpt 路径、iter `52998`、sha；再逐条打印 `w040/seed101` … `heldout/seed105`，每条几秒到十几秒。最后打印评估墙钟（far 实测 25 次 ≈18 min 37 s）。

自检：`$RUN/eval/budget/w040` 下有 `seed101` … `seed110` 十个目录，每个都有 `metrics.csv` 与 `summary.json`；`w000`、`w100`、`heldout` 各 5 个。

### 2.5 audit（可选，2 × 1 min，诊断用，不参与判分）

```bash
LAB34_RUN="$RUN" bash scripts/lab34_budget.sh audit
```

在「带新终止项的训练等价环境」里跑 64 envs × 1000 步，数各终止项触发次数：

- `$RUN/audit/packed/term_audit.md`：训练片段上 error_budget 占多少（很轻 → 终止项几乎不参与，结果多半是 (C) 的伏笔）；
- `$RUN/audit/w040/term_audit.md`：留出窗上占多少（很重 → 与基线的差主要来自「切掉漂移段」）。

### 2.6 report（<1 min）

```bash
LAB34_RUN="$RUN" bash scripts/lab34_budget.sh report
```

预期：打印主表（far vs budget 的完成度 / QC@15,20,25 / TTFB 中位 / MPKPE / root / 虚拟预算终止次数）、逐种子 Δ 表，末行 `[lab34] 判定 (A|B|C|X)：...`；生成 `$RUN/lab34_quality.md|json` 与 `lab34_quality.png`（左：两把尺子对比；右：逐种子 QC@20）。

如果报 `没有 rollout`：说明 2.4 没跑完或 RUN 指错目录。

### 2.7 填 README 并交回

把 `$RUN/README.md` 的 4/5 节填上（主表贴 `lab34_quality.md` 的第 1、4 节即可），然后把三样交回：

1. `bash scripts/lab34_budget.sh report` 的完整输出；
2. `$RUN/README.md`；
3. `$RUN/lab34_quality.json`（或 `.md`）的路径。

## 3 每步自检（出问题先查这张表）

| 步骤 | 预期 | 不对时先查 |
|---|---|---|
| 2.2 build | 5 个 sha + 热启动 sha + 终止项一行 | 数据是否在 `data/processed/`；`scratch/model_49999.pt` 是否存在 |
| 2.3 train 开头 | `terminations` 列表里有 `error_budget`；iters=3000 envs=4096 | 是否用了旧脚本；`--no-budget-term` 是否被误加 |
| 2.3 train 结束 | ckpt `model_52998.pt`，iter 52998 | `status` 看 ckpt_iter；没到就重跑 train |
| 2.4 eval | 25 个 `summary.json` | `FORCE=1` 可重跑；看 `eval/*/seed*/*.log` 尾部 |
| 2.6 report | 主表两行都非 `-` | 2.4 是否 25 次齐全 |

## 4 判分规则（我判分时按这个顺序）

1. 先看 **(X)**：`w000` / `w100` 的 QC@20 与完成度是否都 ≥ 0.95；主探针完成度是否 < 0.30。是 → **(X)**，结论写「终止过狠」，给出要改的那一个旋钮（1.0 s 或 30 cm 二选一）。
2. 再看 **(A)**：QC@20 ≥ 0.75 **且** 完成度 ≥ 0.90。
3. 否则 **(B)**：QC@20 ≥ 0.60 或完成度 ≥ 0.60。
4. 否则 **(C)**。
5. 无论哪个标签，都同时报：QC@15/20/25、TTFB 中位、MPKPE、root、held-out、虚拟预算终止次数，以及**配对 Δ（budget − far，10 个种子）**——只报均值不算过。

## 5 常见问题排查

- **报 `找不到 ckpt`**：train 没跑完或已被删；`bash scripts/lab34_budget.sh status` 看 `ckpt_iter`。
- **报 `ckpt 只到 iter N（< 52998）`**：续训没到终点，重跑 `train`。
- **早期 episode 只有 50–70 步**：终止项在早期更常触发（pilot 也是这样，对照 far 前 8 iter 同样只有 20–78 步）。只要 `Mean reward` 在涨、`error_budget` 读数在降就继续；若 300 iter 后 episode 仍 < 100 步，记下来，判分时归 (X)。
- **`Episode_Termination/error_budget` 一直是 0**：终止项没挂上（看 2.3 开头打印），或阈值单位写错（脚本里是 cm）。
- **eval 的 `fired` 列里没有 error_budget**：正常。eval 用 play 模式的原始终止项；预算终止只在训练/audit 里生效（这是设计，不是 bug）。
- **GPU 被别的进程占着**：6 GB 只能串行；`nvidia-smi` 确认没有残留训练进程再跑。
- **report 里 w000/w100 显示 `-`**：那不是主探针，缺了也能判 (A)/(B)/(C)，但会先触发 (X)，所以还是补跑 eval。

## 6 五个坑（这一格最容易踩的）

1. **别为了好看改阈值**：20 cm / 0.5 s / 25 步豁免是预注册的。想试 30 cm 或 1.0 s，那是对照实验，要另开 RUN 并在判分时标成「第二次尝试」。
2. **别顺手换数据**：本格固定 far 的 3 段 / 2999 帧，否则「终止项」与「数据」两个因素混在一起。
3. **别用完成度当主尺**：完成度对水平漂移不敏感（LAB30/31/32 已三次踩到）；只看完成度会把 (C) 读成「没问题」。
4. **别把 audit 当判分**：audit 是诊断（训练等价环境下终止项有多常触发），判分只看 w040 × 101–110 的 QC@20 与完成度。
5. **别只报均值**：10 个种子的配对 Δ 与逐种子表要一起报；单 seed 的差异只能当观察。

## 7 实测（2026-12-01 跑完，判定 X）

- **判定：**(X) 终止过狠 / starvation（不是「差一点」，是结构性）
- **主探针 w040（10 种子）**：完成度 **0.166**、QC@15 0.024、**QC@20 0.055**、QC@25 0.090、TTFB@20 中位 0.66 s、MPKPE 18.7 cm、root 15.7 cm、虚拟预算终止 0.90 / rollout；配对 Δ（budget − far）**−0.436，0/10 为正**
- **对照 far**：完成度 0.999、QC@20 0.491、TTFB@20 中位 1.68 s、MPKPE 20.9、root 20.2
- **训练窗自检**：w000 **0.999 / QC@20 0.924**（MPKPE 9.3、root 7.9）；w100 **0.109 / 0.031**（MPKPE 25.1、root 23.5）→ 自检门三项不过
- **held-out** fight1 120–140 s：完成度 0.023、QC@20 0.014（MPKPE 7.5、root 1.7）
- **训练曲线**：终值 Mean episode length **167.4 步（3.3 s）** vs far 318.3 步（6.4 s）；Mean reward 6.84 vs 21.46；Episode_Termination/error_budget 9.83 / iter（占终止 49%）
- **audit**：packed 284 集、平均 3.62 s、error_budget 占 0.493、env-step 越界 8.7%；w040 1053 集、平均 **1.17 s**、占 0.585、越界 34.6%
- **墙钟**：训练 1:33:40（3000 iter，1.89 s/iter）；评估 25 次（未单独记录墙钟）

### 7.1 讲评：为什么会这样

1. **终止项在训练片段上「合法地」频繁触发**：把 far 这个已经能跑满 20 s 的策略放进「训练等价环境 + 新终止项」，平均 episode 从 20 s 掉到 **1.92 s**，82% 的 episode 被 error_budget 终止。训练里不存在「先学会、再变准」的路径——每集在 1–3 s 处就被砍，策略看到的几乎全是启动段。
2. **w000 是天然对照组**：far 的干净 w000 rollout 里 mpkpe 最大 **19.46 cm**、越界 0 步 → 终止项在 w000 上从不触发，于是 w000 保住 0.999 / 0.924；w100（dance1 里最快，关节速度 11.6 rad/s）越界步数占 **14.3%** → 几乎每集被杀。**「只有不会被砍的那一段学会了」比「整体变差」更能说明机制**。
3. **不是脚本 bug**：smoke 显示 error_budget 会触发；probe 第 25 步 mpkpe 19.42；audit 触发率与离线虚拟屏方向一致；w000 的「不触发」也符合 far 的 max 19.46。终止项按规格工作，坏的是「用主尺当硬终止」这个设计。
4. **为什么 (X) 不进 (C)**：(C) 是「终止不够，精度没抬起来」；(X) 是「终止把训练毁了」——本臂主探针完成度 0.166、训练窗 w100 0.109，都属于「没学会」，不是「精度没抬起来」。
5. **为什么没有按 (X) 字面直接跑 1.0 s / 30 cm**：先做 30 秒的离线虚拟终止屏（scripts/lab34_virtual_term.py）：w040 在 30 cm / 1.0 s 下中位仍被砍到 5.2 s（22% 起点能活过 10 s），35 cm / 1.0 s 才 9.2 s，40 cm / 1.0 s 才 10.8 s——后两者已经和 QC@20 脱钩。硬终止按主尺设阈值就必然 starvation，按能活下来设阈值就与主尺无关（D50）。

### 7.2 这一格留下的东西

- **正面**：主尺（QC@20 / TTFB）第一次被当成训练信号来用；代价和失效边界都量化了；w000 vs w100 的选择性存活给了一个可复用的诊断套路（干净 rollout 上「越界步占比 + 连续段长度」→ 预测终止项砍伐率）。
- **负面**：硬终止这条线关门。**下一枪 LAB35 = 奖励侧**：新增 r = −mpkpe_cm / 20（权重 1.0），数据 / 迭代 / 种子逐项同 far，判据同 LAB34 的 (A)/(B)/(C)/(X)。

## 8 「做完了」的判定标准

同时满足这四条才算这一格跑完：

1. `$RUN/eval/budget/w040` 有 10 个 `summary.json`，`w000` / `w100` / `heldout` 各 5 个；
2. `bash scripts/lab34_budget.sh report` 末行打印出一个 (A|B|C|X)；
3. `$RUN/README.md` 的 4/5 节已填（主表 + 判定 + 配对 Δ）；
4. 三样交回（report 输出、README、`lab34_quality.json` 路径）。
