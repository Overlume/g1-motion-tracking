# LAB32 讲义：2 段 / 2999 帧 vs 3 段 / 2999 帧——阈值是「帧数」还是「段数」

## 0 这个 lab 要回答什么

LAB31 把「离留出窗多远」这一维关掉了：固定 3 段、帧数 2999，near 与 far 在 dance1 40–60 s 上都是 **0.999**。于是数据侧的结论只剩一句话：

> **2 → 3 段是阈值。** LAB27（2 段 / 1999 帧）只有 0.054，3 段就 0.999。

但这句话**有一个混淆**：LAB27 的 2 段是 **1999 帧**，3 段臂是 **2999 帧**。所以「2 段不够」既可能是

1. **段数不够**（数据被切成 2 段，模型见到的「情节边界」太少）；也可能是
2. **帧数不够**（1999 帧比 2999 帧少 1/3，只是总量不够）。

LAB32 用一个臂把这两个解释分开：**帧数完全对齐（2999），只把段数从 3 改成 2**。

### 0.1 本臂设计

| 项 | 值 |
|---|---|
| 臂 | **two**（只训一个臂） |
| 片段 1 | `data/processed/fight1_s3_000s_20s.npz`（**999 帧**，与 LAB27 / LAB31 完全同一段） |
| 片段 2 | `data/processed/dance1_080s_40s_gfix.npz`（**2000 帧**，dance1 **80–120 s** 连续 40 s，本 lab 现场生成） |
| 合计 | **2999 帧 / 2 段**（与 LAB31 的 near / far 帧数完全相同） |
| 留出 | dance1 **40–60 s**（w040）——two 臂没有训过这一段，与 LAB31 的主探针同一个窗口 |
| 对照 | LAB31 near / far（3 段 / 2999 帧，均 0.999）直接复用；LAB27（2 段 / 1999 帧，0.054）也复用 |

**为什么不是「30 s × 2」**：那样要么得丢掉 fight1（所有对照臂都含它），要么得把 fight1 从 20 s 改成 30 s——都多改了一个因素。本 lab 只改「段数」：fight1 原封不动 999 帧，dance 段从「两段 20 s」变成「一段 40 s」，总数仍是 2999。这也正是 LAB31 讲义 §7.6 预先登记的写法（「2 段但其中一段 40 s，约 3000 帧」）。

**为什么 dance 段选 80–120 s**（而不是 0–40 s）：

1. **帧数对齐**：999 + 2000 = 2999，和 3 段臂一字不差。
2. **速度接近探针**：w040（40–60 s）是 dance1 六窗里最快的（参考关节速度 13.05 rad/s，LAB28 审计）；80–120 s 是 11.69 / 11.84 rad/s，六窗里最接近；0–40 s 只有 4.01 / 8.29。选慢段训、快段考，会把「内容速度不匹配」混进来。
3. **不是邻居**：80–120 s 的左端离 w040 的右端（60 s）还有 20 s，避免「给了邻居」这个解释。

### 0.2 四种读法（跑之前先想清楚）

| 结果（w040 完成度，10 种子） | 标签 | 含义 | 怎么写结论 |
|---|---|---|---|
| **≥ 0.95** | **(T) 帧数就够** | 3000 帧分 2 段也行 | 阈值是**帧数（约 3000 帧）**；D47 的「3 段就够」改成「约 3000 帧就够」；LAB27 的 0.054 是 1999 帧不够 |
| **≤ 0.60** | **(S) 段数不够** | 3000 帧必须至少 3 段 | 「2 → 3 段」升级为「约 3000 帧还必须至少 3 段」；下一臂试 4 段 × 15 s |
| 0.60 到 0.95 之间 | **(M) 中间态** | 帧数与段数各占一部分 | 先看自检窗精度与逐种子分布，再决定加不加 4 段 × 15 s |
| 自检窗有格子低于 0.95 | **(X) 无效** | 训练或评估有问题 | 停，先查 ckpt / params / 评估命令，别解读主探针 |

**护栏**：two 臂必须在**自己训过的两个窗口**上都 ≥ 0.95——dance1 80–120 s（in-sample）与 fight1 S3 0–20 s（in-sample）。护栏 FAIL 时主探针数字不作数。

**必报**（缺一个都不算完）：w040 的完成度均值 + k/10 + CP 95% 下界、MPKPE 与 root（全程 + 前 200 帧）、两个自检窗的精度、held-out fight1 的旁证（只观察）。

### 0.3 成本与产物

| 阶段 | 内容 | 预估 |
|---|---|---|
| build | 生成 dance1 80–120 s（2000 帧），过 D41 闸（max ≤ 20 mm 且 p99 ≤ 20 mm） | **1–2 分钟（CPU）** |
| train | 1 臂 × 3000 iter / 4096 envs，热启动 model_49999 | **≈1 h 33** |
| eval | 25 次：w040 × 10 种子 + 两个自检窗 × 5 种子 + held-out × 5 种子 | **≈18–22 分钟** |
| report | 表 + 判定 + 图 | 秒级 |

总计 **≈1 h 50**；磁盘 ≈500–900 MB（train.log 不入库，但会占空间）。本 lab 只有 **1 次训练**，不需要串行排队。工具已冒烟：3 iter / 64 envs 通过、`motion_ends = [999 2999]`、合计 2999 帧，冒烟产物已删。

### 0.4 什么时候停下来

- 主探针 ≥ 0.95 且自检 PASS → 直接出 (T)，不用再补点。
- 主探针 ≤ 0.60 且自检 PASS → 直接出 (S)，不要再加密 20 s 窗口（数据侧网格已到底）。
- 自检 FAIL → **停**，先修训练/评估，别解读主探针。

---

## 1 协议（与 M4 / LAB27 / LAB30 / LAB31 完全一致）

| 项 | 值 |
|---|---|
| 任务 | Mjlab-Tracking-Flat-Unitree-G1 |
| 热启动 | `scratch/model_49999.pt`（sha256 **f1bc404f**…f22319） |
| 训练 | 3000 iter，4096 envs，agent seed 0，num-steps-per-env 24，DR 默认（三项 startup DR） |
| 终点 | iter **52998**（= 49999 + 2999，与 M4 / LAB27 / LAB29 / LAB30 / LAB31 同） |
| 训练片段 | fight1 S3 0–20 s（999 帧）+ dance1 80–120 s（2000 帧） |
| 期望 motion_ends | **[999 2999]**（合计 2999 帧） |
| 期望 motion_names | `fight1_s3_000s_20s`、`dance1_080s_40s_gfix` |
| 主探针 | dance1 40–60 s（`dance1_040s_20s_gfix.npz`），种子 101–110 |
| 自检 | dance1 80–120 s（本臂片段，5 种子 101–105）、fight1 S3 0–20 s（本臂片段，5 种子） |
| 旁证 | fight1 S3 120–140 s（held-out，5 种子，只观察） |
| 评估 | `MUJOCO_GL=egl scripts/eval_tracking.py`，默认终止开、不扰动、不保留 startup DR |
| 参考点 | M4 / LAB27 取 LAB28 run，LAB30 取 LAB30 run，near / far 取 LAB31 run（同协议同种子） |

---

## 2 七步（照着做；训练可中断，重跑同一条命令即续训）

### 步骤 0：开工核对（约 1 分钟）

```bash
cd ~/embodiedAI/supermimic-replica/ai-ws/supermimic-dsh
git status --porcelain
git log --oneline -1
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv
sha256sum scratch/model_49999.pt
df -h . | tail -1
ls -1 data/processed/fight1_s3_000s_20s.npz data/processed/dance1_040s_20s_gfix.npz data/processed/lafan_dance1_subject1.npz
```

预期：git 干净、最新提交是 LAB32 讲义那条、GPU 已用小于 1 GB、warm start sha 以 **f1bc404f** 开头、磁盘剩余大于 3 GB、三个 npz 都存在。

**自检**：warm start 的 sha 不是 f1bc404f 开头 → 停，别训（热启动错了会毁掉与 M4/LAB31 的可比性）。

### 步骤 1：先写预测（约 3 分钟）

打开 `docs/learning/LAB32-prediction.md`，在每题下面的「你的答案」写一行再往下。**先写再看结果**，否则这一轮的训练就白跑了。

### 步骤 2：建本次 run 目录（约 1 分钟）

```bash
cd ~/embodiedAI/supermimic-replica/ai-ws/supermimic-dsh
RUN=runs/20261130-001-lab32-twoseg
mkdir -p "$RUN"
cat > "$RUN/README.md" <<'EOF'
# LAB32 two segments（2 段 / 2999 帧）

- 目的：分离「帧数」与「段数」。LAB27 的 2 段只有 1999 帧，LAB31 的 3 段是 2999 帧。
- 本臂：fight1 S3 0–20 s（999 帧）+ dance1 80–120 s（2000 帧）= 2999 帧 / 2 段。
- 假设：若 (T)，阈值是帧数（约 3000 帧）；若 (S)，3000 帧还必须至少 3 段。
- 配置：3000 iter、4096 envs、seed 0、热启动 model_49999（f1bc404f…f22319），终点 iter 52998。
- 主探针：w040 × 种子 101–110；自检 2 窗 × 5；held-out × 5 → 共 25 次。
- 结果：（跑完填）
EOF
ls "$RUN"
```

**自检**：`ls "$RUN"` **只能**列出 `README.md`。如果列出几十个目录，说明 `RUN` 被设成了 `runs` 本身——立刻停，删掉误写的 README 再重来。

### 步骤 3：build（生成 40 s 窗口，约 1–2 分钟）

```bash
cd ~/embodiedAI/supermimic-replica/ai-ws/supermimic-dsh
RUN=runs/20261130-001-lab32-twoseg
LAB32_RUN="$RUN" bash scripts/lab32_twoseg.sh build
```

预期：打印 `[gate] PASS（max 6.3 mm / p99 2.5 mm，阈值 20/20）`，然后打印 two 臂的两段与「留出：dance1 40–60 s」。

**自检**：gate 必须是 **PASS**；FAIL（穿地超过 20 mm）就停，把 `[gate]` 那行贴给我——不要带着坏参考去训练。

### 步骤 4：训练（≈1 h 33，可中断续训）

```bash
cd ~/embodiedAI/supermimic-replica/ai-ws/supermimic-dsh
RUN=runs/20261130-001-lab32-twoseg
LAB32_RUN="$RUN" bash scripts/lab32_twoseg.sh train > "$RUN/train.log" 2>&1
echo EXIT=$?
tail -20 "$RUN/train.log"
```

预期日志开头：

```
[lab27] 已打包 2 段 -> .../arms/two/motion_packed
[lab27] motion_ends（累计帧）= [999, 2999]，合计 2999 帧
[lab27]   fight1_s3_000s_20s.npz：999 帧
[lab27]   dance1_080s_40s_gfix.npz：2000 帧
```

想边跑边看进度，另开一个终端：

```bash
cd ~/embodiedAI/supermimic-replica/ai-ws/supermimic-dsh
tail -f runs/20261130-001-lab32-twoseg/train.log
```

**中断了怎么办**：直接重跑步骤 4 的同一条命令。脚本会从 `arms/two/logs/…/model_*.pt` 里找最新 ckpt，续训到 52998；已到位会打印「无需再训」。

**训练完成后核对**（这一步不做，后面的数字都不可信）：

```bash
cd ~/embodiedAI/supermimic-replica/ai-ws/supermimic-dsh
RUN=runs/20261130-001-lab32-twoseg
LAB32_RUN="$RUN" bash scripts/lab32_twoseg.sh status
P=$(ls -d "$RUN"/arms/two/logs/g1_tracking/*/params | grep -v pretrained)
grep -n 'motion_file' "$P/env.yaml"
grep -n 'num_envs|max_iterations|seed' "$P/env.yaml" "$P/agent.yaml" | head -6
environment/.venv/bin/python - <<PY
import json, numpy as np
b = "$RUN/arms/two/motion_packed/"
print("ends", np.load(b + "motion_ends.npy").tolist())
print("names", json.load(open(b + "motion_names.json")))
PY
sha256sum "$RUN"/arms/two/logs/g1_tracking/*/model_52998.pt
```

预期：`ckpt_iter=52998`；`motion_file` 指向 `…/arms/two/motion_packed`；`num_envs: 4096`、`max_iterations: 3000`、`seed: 0`；`ends [999, 2999]`；names 是 `fight1_s3_000s_20s` / `dance1_080s_40s_gfix`；最后一行是 ckpt 的 sha256（记下来，报告里要用）。

### 步骤 5：评估（≈18–22 分钟，25 次）

```bash
cd ~/embodiedAI/supermimic-replica/ai-ws/supermimic-dsh
RUN=runs/20261130-001-lab32-twoseg
LAB32_RUN="$RUN" bash scripts/lab32_twoseg.sh eval 2>&1 | tee "$RUN/eval.log"
```

逐格打印 `w040/seed101`、`s80_120/seed101` 这样的行；已有 summary.json 的格会打印 skip（断了重跑就是续跑）。

**自检**：最后一行打印「评估墙钟」；`find "$RUN/eval/two" -name summary.json | wc -l` 应该是 **25**。

### 步骤 6：出表、按顺序读数（约 2 分钟）

```bash
cd ~/embodiedAI/supermimic-replica/ai-ws/supermimic-dsh
RUN=runs/20261130-001-lab32-twoseg
LAB32_RUN="$RUN" bash scripts/lab32_twoseg.sh report
cat "$RUN/lab32_twoseg.md"
ls -l outputs/figures/lab32_twoseg.png
```

**读数顺序**（别跳）：

1. 先看「自检门」：dance1 80–120 s 与 fight1 0–20 s 都 ≥ 0.95 吗？FAIL 就停。
2. 再看主探针表：two 的 w040 完成度与 n（n 必须是 10）。
3. 看 Δ（two − 3 段均值）、k/10 与 CP 下界，以及判定标签 (T)/(S)/(M)/(X)。
4. 看 MPKPE：two 的 w040 与两个自检窗都是同协议，可以横比；但别把 LAB27 的 13.3 cm 拿来并列——它只活了 54 帧（D42 决定 2）。
5. 最后看 held-out（只观察）：two 的 fight1 held-out 是多少帧、与同视界精度。

### 步骤 7：把结果贴给我（不要自己改文档）

```bash
cd ~/embodiedAI/supermimic-replica/ai-ws/supermimic-dsh
RUN=runs/20261130-001-lab32-twoseg
cat "$RUN/lab32_twoseg.md"
LAB32_RUN="$RUN" bash scripts/lab32_twoseg.sh status
sha256sum "$RUN"/arms/two/logs/g1_tracking/*/model_52998.pt
```

把这三段的输出贴过来即可。**判分、README、八处文档同步、commit/push 由智能体做**（本轮教学约定）；你只需要确认 `git status` 里没有你不想提交的东西。

---

## 3 通过判定（8 条，全过才算这一轮做完）

1. ckpt 的 iter 是 52998，`motion_ends = [999 2999]`，names 与设计一致。
2. `num_envs = 4096`、`max_iterations = 3000`、agent seed = 0（params/*.yaml 可查）。
3. 25 个 summary.json 齐全（w040 × 10 + 自检 2 窗 × 5 + held-out × 5），且 checkpoint 字段都指向本轮 ckpt。
4. 自检门 PASS：dance1 80–120 s 与 fight1 0–20 s 都 ≥ 0.95。
5. 主探针 n = 10，写出完成度均值、k/10、CP 95% 下界、MPKPE、root。
6. 明确给出 (T)/(S)/(M)/(X) 标签 + Δ 数值 + 判据引用。
7. 结论里写了「完成度只反映 20 s 内不终止；终止只看 z」与「单训练 seed」两条限制。
8. 结果已贴给智能体（文档同步与 push 由智能体完成）。

---

## 4 常见问题

| 现象 | 原因 | 处理 |
|---|---|---|
| `[ERR] RUN 不能是 runs 本身` | RUN 设成了 runs | 用步骤 2 的完整目录名 |
| `[ERR] 找不到 ckpt` | 训练没跑或跑在别的 run | 先跑 train，或确认 LAB32_RUN 一致 |
| `[ERR] ckpt 只到 iter 50001…` | 只跑过冒烟或训练被中断 | 重跑 train（自动续训） |
| gate FAIL | 80–120 s 这段穿地超过 20 mm | 停，把 `[gate]` 行贴给智能体，不要训练 |
| OOM / CUDA out of memory | 4096 envs 在 6 GB 上满载 | 关浏览器/其他 CUDA 进程；不要减小 envs |
| 某格一直 skip | 已有 summary.json | 想重跑就 `LAB32_FORCE=1` 再跑 eval |
| 判定显示 `(X) 无效` | 自检门 FAIL | 先看自检窗的 summary.json，别解读主探针 |
| `Command python not found` | 系统没有 python 这个别名 | 一律用 `environment/.venv/bin/python`（本讲义已写死） |

---

## 5 五个坑

1. **把 in-sample 当泛化**：自检窗 0.999 只说明「记住了训过的段」，主探针才是结论。
2. **完成度饱和就收工**：本项目终止只约束 z 方向 ±0.25 m，水平漂 20 cm 不终止；必须同时看 MPKPE/root（LAB30/31 都是 0.999 + 20 cm 上下）。
3. **拿不同存活长度的 MPKPE 互比**：LAB27 的 13.3 cm 只覆盖 54 帧，不能与 two 并列。
4. **用 `tee` 把训练日志打到终端**：train.log 几百 MB，会卡住终端；训练重定向到文件，另开窗口 `tail -f`。
5. **30 s × 2 的写法**：那是另一个实验（会改 fight1 或丢 fight1）；本 lab 的 2 段是「999 + 2000」，帧数对齐 2999 才是单因素。

---

## 6 分支预案

| 实测 | 下一步 |
|---|---|
| (T) 2 段也 0.999 | 阈值是帧数；改写 D47 决定 1、REPORT §2.5.25 第 2 条、README 结果表；数据侧正式关门，转方法侧或交付收尾 |
| (S) 2 段塌到 0.6 以下 | 阈值是段数；下一臂 4 段 × 15 s（3000 帧）分「段数」与「每段多样性」；再决定是否转方法侧 |
| (M) 中间态 | 先看逐种子分布与自检精度，再决定是否加 4 段 × 15 s 对照臂 |
| 自检 FAIL | 停，不解读主探针；先查 ckpt/params/评估命令 |

---

## 7 结果

> 2026-11-30 16:15 用户交回 `lab32_twoseg.md` 与 README，本节由智能体填。

### 7.1 时间线

- 12:32 build 完成、训练启动；15:08 存 `model_52998.pt`，训练墙钟 **9615 s（2 h 40 min）**。
- 15:22 eval 启动、15:39 结束，25 次评估 **1117 s（18 min 37 s）**。
- 总 **≈3 h 05**（讲义估 1 h 50；训练单 iter 3.35 s，LAB31 约 1.9 s，慢 1.7 倍，原因未查）。

### 7.2 协议核对

- `motion_ends = [999 2999]` → 999 + 2000 = **2999 帧 / 2 段**，与 LAB31 的 3 段逐帧相同。
- 3000 iter × 4096 envs × seed 0；热启动 model_49999（f1bc404f…f22319）、终点 model_52998（sha fddbe5ea…32cb2d）。
- `params/env.yaml` 与 LAB31 far 臂归一化后**只差 `run_name`** → 本轮只改数据段数。
- eval：terminations 开（`ignore_terminations=false`）、`perturb=null`、种子 101–110（w040）+ 101–105（其余三窗），共 25 次。

### 7.3 主探针（dance1 40–60 s，w040）

| 策略 | 训练片段 | 帧数 | 完成度 | n | MPKPE (cm) | root (cm) |
|---|---|---|---|---|---|---|
| M4（1 段） | fight1 | 999 | 0.115 | 10 | 24.6 | 22.6 |
| LAB27（2 段） | fight1 + w000 | 1999 | 0.054 | 10 | 13.3 | 10.7 |
| LAB31 near（3 段） | fight1 + w020 + w060 | 2999 | 0.999 | 10 | 19.1 | 17.8 |
| LAB31 far（3 段） | fight1 + w000 + w100 | 2999 | 0.999 | 10 | 20.9 | 20.2 |
| LAB30（5 段） | fight1 + w000/020/060/100 | 4999 | 0.999 | 10 | 20.8 | - |
| **two（2 段）** | fight1 + dance1 80–120 s | **2999** | **0.302** | 10 | **17.2** | **16.5** |

Δ（two − 3 段均值）= **−0.697**；k = **0/10**，CP 95% 下界 0.000。

### 7.4 自检门（PASS）

- dance1 80–120 s：**1.000**（5/5），MPKPE 6.9 cm。
- fight1 S3 0–20 s：**0.999**（5/5），MPKPE 12.6 cm。
- held-out fight1 120–140 s（旁证）：**0.100**（5/5，92 帧，25.0 cm）≈ M4 的 0.099。

### 7.5 判定

- **(S) 段数不够**：主探针 0.302（10 个种子 0.302–0.303，全部 ≤ 0.60），自检门 PASS → 不是训练/评估坏了，是结构不够。
- 失效形态：`fall_detected=false`，`ee_body_pos` 在 **6.04 s** 终止（301/603/904 步 reset 3 次）；3 段臂是 `motion_end` 跑满 20 s。
- 含义：约 3000 帧还必须至少 3 段；D47 决定 1 的「3 段就够」改写为「≥3 段、约 3000 帧」。

### 7.6 精度与同视界

| 窗口 | MPKPE 全程 | root 全程 | MPKPE 前 200 帧 | root 前 200 帧 | 存活帧中位 |
|---|---|---|---|---|---|
| w040 主探针 | 17.2 | 16.5 | 16.5 | 16.1 | 302 |
| dance1 80–120 s 自检 | 6.9 | 5.7 | 6.3 | 5.3 | 1999 |
| fight1 0–20 s 自检 | 12.6 | 11.4 | 7.9 | 6.2 | 998 |
| fight1 120–140 s held-out | 25.0 | 23.4 | 25.0 | 23.4 | 92 |

精度没有变好：前 200 帧 16.5 比 near 14.9 / far 15.2 还差；17.2（302 帧口径）仍高于自检 dance 的 6.9。

### 7.7 局限

- 2 段臂是 20 s + 40 s、3 段臂是 3 × 20 s → 「段数」与「每段时长/段内多样性」同时变；严格只能写「2 段 2999 帧不够」。
- 每臂 1 个训练 seed；held-out 只 5 种子；未做视频核验；「4 段 × 15 s」没做。
- 完成度只反映「20 s 内没被终止」，终止判据只约束 z ±0.25 m → 必须同时看 MPKPE/root。

### 7.8 文档动作

- REPORT §2.5.26 + §3 第 22 条 + §4 第 22 条、D48、STATE 新节、PLAN 勾选与实测、ARTIFACT_INDEX 新节、README 结果行、本讲义 §7、预测参考回答、run README 10 节。
