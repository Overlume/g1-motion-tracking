# LAB30 —— 留两窗训练：覆盖率到底能不能外溢

> 面向：你自己动手跑。命令全部写死、可直接粘贴（**不要**把尖括号 `<…>` 当占位符，这里没有占位符）。
> 上接：LAB29（全段覆盖训练，D45）。LAB29 的判据是 in-sample 的，本 lab 是它的补丁。

## 0. 目标与已知

### 0.1 这个 lab 要回答什么

一句话：**把 dance1 的某两个 20 s 窗口刻意排除在训练之外，模型还能不能跟这两个窗口？**

- 能（显著高于两个基线）→ 「练相邻窗口」真的能带来该窗口的能力，数据侧覆盖路线成立，可以继续加数据。
- 不能（停在基线）→ 模型学到的是**窗口级记忆**，不是动作级技能。LAB28 的「内容相似」只是同窗巧合，数据侧到此为止，转方法侧。

### 0.2 已知数字（不要重新发明）

dance1 六窗口完成度（LAB28，20 种子 101–120 的均值）：

| 窗口 | 0–20 s | 20–40 s | 40–60 s | 60–80 s | 80–100 s | 100–120 s |
|---|---|---|---|---|---|---|
| M4（1 段） | 0.484 | 0.070 | **0.115** | 0.061 | **0.191** | 0.064 |
| LAB27（2 段） | 0.999 | 0.244 | **0.055** | 0.108 | **0.309** | 0.101 |
| LAB29（7 段，全训） | 0.999 | 0.999 | 0.999 | 0.999 | 0.999 | 0.999 |

其它已知：

- LAB29 的六个 0.999 是 **in-sample**（这六窗就是训练数据）；train 窗口 MPKPE 从 M4 的 5.65 cm 掉到 17.75 cm，root 3.86 → 16.49 cm。
- LAB29 的 fight1：train 0.999、heldout（S3 120 s）0.094、unseen（S2 134 s）0.065。
- 所以本轮不能用「完成度 0.999」当证据，必须**留出没训练过的窗口**。

### 0.3 为什么不是「偏移 +10 s 探针」（我原计划作废的原因）

我最初想用 dance1 的 10–30 / 30–50 / … 这些**偏移窗口**做零训练探针。查证后作废：

- LAB29 训的六段覆盖 0–120 s **连续区间**。任何落在 0–120 s 里的 20 s 窗口，它的每一帧都在训练集里，只是 episode 起点不同。
- 所以偏移窗口只能检验「从不同相位起跑」，**检验不了「没见过的窗口」**。

唯一干净的检验：训练时**故意不练**几个窗口，再评估它们。

### 0.4 训练哪 5 段、丢哪两段、为什么

- 训练 5 段：`data/processed/fight1_s3_000s_20s.npz` + dance1 的 **0–20 / 20–40 / 60–80 / 100–120 s** 四段（共 6999 − 2000 = 4999 帧）。
- **丢掉 40–60 s 与 80–100 s**（只评估、不训练）。
- 为什么是这两段：
  1. 它们**两侧都挨着训练窗**（40–60 邻 20–40 与 60–80；80–100 邻 60–80 与 100–120）→ 如果「内容相似」成立，正好应该被邻居带起来。
  2. 两个窗口的基线一低一高（LAB27 0.055 / 0.309），能看出「基线高的窗是不是更容易被拉起」。
  3. 非相邻（隔 20 s），避免只检验「同一段动作的连续记忆」。

### 0.5 三种读法（写预测时先选一种）

| 结果 | 判据（两个留出窗都与「较好基线」比） | 含义 |
|---|---|---|
| **(A) 覆盖可外溢** | 两窗都 ≥ 较好基线 + 0.02 | 练邻居就能跟 → 数据侧加数据有效 |
| **(B) 窗口级记忆** | 两窗都 < 较好基线 + 0.02 | 只会背窗口 → 数据侧到此为止，转方法侧 |
| **(C) 部分外溢** | 一高一低 | 逐窗查动作组成（速度/腾空/接触） |

### 0.6 成本

- 训练 5 段 3000 iter / 4096 envs：≈ **1 h 36 min**（LAB29 实测 1 h 36 min 15 s，段数更少只会更快）。
- 评估 9 窗口 × 10 种子 = 90 次：≈ **1 h**（LAB29 实测 39.6 s/次）。
- 合计 ≈ **2 h 40 min**；磁盘 ≈ 500 MB（train.log 占大头，提交前删）。

## 1. 协议（固定，不要改）

| 项 | 值 |
|---|---|
| 训练片段 | fight1 S3 0–20 s + dance1 0/20/60/100 s（5 段） |
| 热启动 | `scratch/model_49999.pt`（sha `f1bc404f…f22319`） |
| 训练 | 3000 iter、4096 envs、`--agent.seed 0`、DR 默认、终点 iter 52998 |
| 评估 ckpt | 本 run 的 `model_52998.pt`（脚本会校验 iter ≥ 52998） |
| 评估窗口 | train / heldout / unseen / dance1 六窗 |
| 种子 | 101–110（10 个） |
| 观察指标 | 完成度、存活帧、MPKPE、root 误差 |
| 基线 | M4 与 LAB27 取自 `runs/20261126-001-lab28-window-curve` 与 `runs/20261125-004-lab27-multiclip`（同协议同种子，**不重跑**） |

## 2. 步骤

### 步骤 0：开工核对（1 分钟）

```bash
cd ~/embodiedAI/supermimic-replica/ai-ws/supermimic-dsh
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv
ls -l scratch/model_49999.pt
sha256sum scratch/model_49999.pt
ls data/processed/dance1_0*_20s_gfix.npz
ls runs/*.md runs/*.json 2>/dev/null    # 必须没有输出；有输出说明 runs 根目录又被污染了
```

期望：GPU 空闲（占用 < 500 MiB）；权重存在且 sha 以 `f1bc404f` 开头、以 `f22319` 结尾；六个窗口文件都在；最后一条**没有输出**。

### 步骤 1：写预测（5 分钟，先写再跑）

打开 `docs/learning/LAB30-prediction.md`，把 5 题答案写在每题下面。**跑完再改就不算预测了。**

### 步骤 2：建 run 目录 + README 骨架

```bash
RUN=runs/20261129-001-lab30-loo
mkdir -p "$RUN"
cat > "$RUN/README.md" <<'EOF'
# LAB30 留两窗训练（5 段，丢掉 dance1 40–60 s 与 80–100 s）

- 目的：LAB29 的六个 0.999 是 in-sample；本 lab 留出两窗，检验覆盖率能否外溢。
- 假设：若「内容相似」成立，两个留出窗应显著高于 M4 / LAB27 的较好基线（+0.02）。
- 配置：5 段（fight1 S3 0–20 s + dance1 0/20/60/100 s）、ckpt 热启动 model_49999、3000 iter、4096 envs、seed 0、终点 iter 52998。
- 评估：9 窗口 × 种子 101–110；基线取自 LAB28 / LAB27。
- 结果：（跑完填）
- 下一步：（填）
EOF
ls -l "$RUN"
```

期望：只有 `README.md`。

### 步骤 3：训练（≈1 h 36 min，可中断续训）

```bash
RUN=runs/20261129-001-lab30-loo
LAB30_RUN="$RUN" bash scripts/lab30_loo.sh train 2>&1 | tee "$RUN/train.log"
```

- 脚本会先打印 6 个窗口的 sha 前 8 位（已存在就跳过），再打印「训练片段（5 段）」与「被留出的窗口」。
- 跑到一半要停：`Ctrl-C` 或关终端都行。**重跑同一条命令 = 续训**（脚本用 `--resume`，从最新 ckpt 续到 52998）。
- 看到 `saved model_52998.pt` 或训练结束的 iter 52998 就算完成。
- 自检：

```bash
RUN=runs/20261129-001-lab30-loo
environment/.venv/bin/python - <<'PY'
import numpy as np, glob, os
run = "runs/20261129-001-lab30-loo"
ends = np.load(os.path.join(run, "motion_packed", "motion_ends.npy"))
print("motion_ends:", ends.tolist(), "（应 [999 1999 2999 3999 4999]）")
ck = sorted(glob.glob(os.path.join(run, "logs/g1_tracking/*/model_*.pt")))
print("last ckpt:", ck[-1])
PY
```

### 步骤 4：评估（≈1 h，90 次，别中断）

```bash
RUN=runs/20261129-001-lab30-loo
LAB30_RUN="$RUN" bash scripts/lab30_loo.sh eval 2>&1 | tee "$RUN/eval.log"
```

- 脚本先校验 ckpt iter ≥ 52998；不够会直接报错让你回去训练。
- 每格一行，已有 `summary.json` 的会自动跳过 → 中断后重跑同一条即可续做。

### 步骤 5：出表 + 按顺序读数

```bash
RUN=runs/20261129-001-lab30-loo
LAB30_RUN="$RUN" bash scripts/lab30_loo.sh report
bash scripts/lab30_loo.sh show 2>/dev/null || cat "$RUN/lab30_loo.md"
```

读数顺序（**不要跳**）：

1. 四个训练窗（0–20 / 20–40 / 60–80 / 100–120 s）完成度是否 ≥ 0.95。没到 → 训练有问题，后面全部作废。
2. 两个 ★留出窗（40–60 / 80–100 s）的 Δ（相对较好基线）。对照 §0.5 判 (A)/(B)/(C)。
3. 精度列：MPKPE / root 有没有朝基线靠（完成度没起来也可能部分学会）。
4. fight1 三窗口：train 应 0.999；heldout / unseen 和 LAB29 的 0.094 / 0.065 比，看少练两段有没有伤到别的动作。

### 步骤 6：填 README + 同步文档（本轮由讲义的「七处」决定，别只改 README）

按顺序改：

1. `$RUN/README.md`：协议核对表、时间线（起止时刻 + 墙钟）、结果表、判读 4–6 条、局限、文件清单、复现命令。
2. `docs/learning/LAB30-loo.md` 的 §7（把「待填」换成实测）。
3. `docs/REPORT.md`：新增一节（§2.5.24 起）+ §3 关键发现 + §4 局限。
4. `docs/DECISIONS.md`：新增 `D46`（实测 + 判读 + 决定）。
5. `docs/STATE.md`：头部日期/阶段 + 末尾「LAB30 结果」节。
6. `docs/PLAN.md`：LAB30 打勾 + 实测一行。
7. `docs/ARTIFACT_INDEX.md`：新增当天节。
8. `README.md`：结果表加一行。
9. `docs/handoffs/HANDOFF.md`（本地、不入库）：最新提交、进展、下一步。

### 步骤 7：提交 + push

```bash
git status --short
git add -A
git commit -m "feat(lab30): 留两窗训练——覆盖率能否外溢（5 段，丢 40–60/80–100）"
```

push 用项目里那套 credential helper（在网关上很慢，别在前台等太久）：

```bash
cat > /tmp/push30.sh <<'EOF'
#!/usr/bin/env bash
cd ~/embodiedAI/supermimic-replica/ai-ws/supermimic-dsh
GIT_TERMINAL_PROMPT=0 git -c 'credential.helper=!"/mnt/c/Program Files/Git/mingw64/bin/git-credential-manager.exe"' push origin main
EOF
bash /tmp/push30.sh
```

**注意**：`train.log`（约 400 MB）不要提交；它在 `$RUN` 下，而 `.gitignore` 只放行 `runs/<run>/*.md|json` 和 `*/*/summary.json`，所以默认不会进库——提交前用 `git status --short` 确认没有它。

## 3. 通过判定（做完要能全部答「是」）

1. `motion_ends` = `[999 1999 2999 3999 4999]`（5 段，顺序对）。
2. 本 run 的 `model_52998.pt` 存在，且 90 个 `summary.json` 的 `checkpoint` 字段都指向它。
3. 四个训练窗完成度 ≥ 0.95。
4. 两个 ★留出窗的 Δ 已算，且能明确说出属于 (A)/(B)/(C)。
5. 「判据」是跑之前写好的，没有跑完再改。
6. 报告里没有把完成度当唯一证据（至少同时写了 MPKPE / root）。
7. README 里有时间线、协议核对、结果、判读、局限。
8. REPORT / DECISIONS / STATE / PLAN / ARTIFACT_INDEX / README / HANDOFF 都已改。
9. 提交信息说明了「留哪两窗」，且 `train.log` 没入库。

## 4. 常见问题

| 现象 | 原因 / 处理 |
|---|---|
| `[ERR] ckpt 只到 iter 50001（< 52998）` | 训练没跑完；重跑步骤 3 续训 |
| 训练中途死掉，重跑又从 49999 开始 | 检查是不是换了 `LAB30_RUN` 路径；续训只认同一 run 目录里的 ckpt |
| `找不到 LAB30 ckpt` | `$RUN/logs/g1_tracking/*/model_*.pt` 不存在：训练没开始或路径写错 |
| 报告里格子数是 0 | 评估没跑或路径不对；`ls $RUN/eval/lab30/*/seed101/summary.json` 看一眼 |
| 留出窗 Δ 正好 ±0.00x | 阈值 +0.02 是预测时定的；不要因为「差一点」就改判据 |
| 报告图标题是英文 | 正常：matplotlib 默认字体没有中文字形，图用 ASCII |
| push 卡住 / 超时 | 用步骤 7 的脚本在后台跑；不要在前台等 |

## 5. 五个坑

1. **把 0–20 s 也丢掉**：那是 LAB27 唯一训过的 dance1 窗口，丢了会同时改变两个变量。本 lab 只丢 40–60 与 80–100。
2. **重跑基线**：M4 / LAB27 的数字已经被 LAB28 固定（同种子），重跑只会引入翻转噪声（D28）。
3. **用完成度当唯一证据**：完成度会饱和（LAB29 已证），必须配 MPKPE / root。
4. **跑完再改判据**：判据写在 §0.5，跑之前先选。改了就变成「事后拟合」。
5. **提交 train.log**：400 MB，绝对不要 `git add -A` 之后不看 `git status` 就提交。

## 6. 分支预案

- **(A)**：数据侧继续。下一步不是「再多训几段 dance1」，而是**换动作家族**（GMR 转新片段）或**同一动作的更多片段**，验证「内容覆盖」是否可跨动作迁移。
- **(B)**：数据侧到此为止。下一步转方法侧：参考可行性（D41）、观测（D42 的规范化坐标 + 多片段）、训练目标（完成度 vs 精度）。**不要**再写「加数据就能泛化」。
- **(C)**：逐窗查动作组成——关节速度、腾空比例、接触时长（LAB28 的 audit 已有速度列），看被拉起的窗和被丢的窗差在哪。

## 7. 结果

（跑完填。表格式同 LAB29 §7：两留出窗 + 四训练窗 + fight1 三窗，完成度 / 存活 / MPKPE / root，最后写属于 (A)/(B)/(C) 与一句结论。）
