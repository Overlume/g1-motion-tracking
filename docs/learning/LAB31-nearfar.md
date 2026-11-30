# LAB31 讲义：near vs far —— 固定片段数，只改「离留出窗多远」

## 0 这个 lab 要回答什么

上一轮 LAB30 得到了一个漂亮的数字，但**归因不干净**：

| 策略 | 训练片段数 | dance1 40–60 s 完成度 | MPKPE |
|---|---|---|---|
| M4 | 1（fight1） | 0.115 | 24.6 cm |
| LAB27 | 2（fight1 + dance1 0–20 s） | 0.054 | 13.3 cm（只活了 54 帧，不可直接比） |
| LAB30 | 5（fight1 + 0/20/60/100 s，**故意留出 40–60 s**） | **0.999** | 20.8 cm |

从 2 段到 5 段，同时改了两件事：

1. **片段数**从 2 变成 5（数据量、动作多样性都变了）；
2. 新增的 20–40 s 与 60–80 s **紧贴**着被留出的 40–60 s（内容邻接）。

所以「0.055 → 0.999」既可能是「邻居帮了忙」，也可能只是「多给几段就够了」。**LAB31 固定片段数 = 3，只改距离**，把这两件事拆开。

### 0.1 两臂设计

| 臂 | 训练片段（固定 3 段） | 与被留出窗（40–60 s）的距离 |
|---|---|---|
| **near** | fight1 + dance1 **20–40 s** + **60–80 s** | 两侧**紧贴**（间隔 0 s） |
| **far** | fight1 + dance1 **0–20 s** + **100–120 s** | 20 s 与 40 s |

两臂都**不训** dance1 40–60 s（w040），都用同一套超参、同一个热启动权重、同一个训练 seed。

为什么 far 选 0–20 s 与 100–120 s：0–20 s 正是 LAB27 已经训过的那一段（所以 far = LAB27 再加一段远的），100–120 s 离 w040 有 40 s；两段都不贴着 w040。

为什么不用 80–100 s 当第二个探针：near 的 60–80 s 右端就是 80 s、far 的 100–120 s 左端也是 100 s，都会邻接 80–100 s，污染对照。

### 0.2 三种读法（跑之前先想清楚）

| 结果 | 标签 | 含义 | 怎么写结论 |
|---|---|---|---|
| near ≥ 0.95 且 far ≤ 0.60，Δ ≥ +0.20 | **(N)** | 邻接成立 | 外溢靠**内容邻居**；「片段数」不是主因 |
| 两臂都 ≥ 0.95，且 Δ 绝对值 < 0.10 | **(F)** | 片段数/多样性 | 3 段就够；LAB27 的 0.055 是「2 段太少」，不是「离得远」 |
| 两臂都 < 0.60 | **(X)** | 3 段不够 | LAB30 的 0.999 需要 5 段/更多帧数 |
| 其余 | **(M)** | 中间态 | 邻接与片段数各占一部分；看精度再决定第三臂 |

护栏：两臂在**自己训过的两个 dance 窗**上都必须 ≥ 0.95，否则本轮的探针数字不作数（先查训练/评估）。

### 0.3 成本与产物

| 阶段 | 内容 | 预估 |
|---|---|---|
| build | 检查 7 个输入 npz/sha，缺的现场生成 | 秒级（本机都已有） |
| train | 2 臂 × 3000 iter（4096 envs，热启动 model_49999） | **≈2 h 40 – 3 h** |
| eval | 每臂 25 次（w040×10 + 自检 2 窗×5 + heldout×5），共 50 次 | **≈31 min** |
| report | 表 + 判定 + 图 | 秒级 |

总计 **≈3 h 15 – 3 h 35**；磁盘 ≈600–700 MB（train.log 不入库）。GPU 只有 6 GB，两臂**必须串行**训练。

### 0.4 什么时候停下来

- 主探针两臂都 0.999、自检也过 → 直接出 (F)，不用再加点。
- 两臂都塌（< 0.60）→ 出 (X)，不要再加密「距离」这一维（20 s 网格已经没有更细的点了）。
- 自检 FAIL → **停**，先修训练/评估，别解读主探针。

---

## 1 协议（与 M4 / LAB27 / LAB30 完全一致）

| 项 | 值 |
|---|---|
| 任务 | Mjlab-Tracking-Flat-Unitree-G1 |
| 热启动 | scratch/model_49999.pt（sha256 f1bc404f…f22319） |
| 训练 | 3000 iter，4096 envs，agent seed 0，num-steps-per-env 24，DR 默认（三项 startup DR） |
| 终点 | iter **52998**（= 49999 + 2999，与 M4/LAB27/LAB29/LAB30 同） |
| near 段 | data/processed/fight1_s3_000s_20s.npz（965f2c4b…b66c66）+ dance1_020s_20s_gfix.npz（3d19b4ea）+ dance1_060s_20s_gfix.npz（5dbd4a04） |
| far 段 | fight1 + dance1_000s_20s_gfix.npz（a5961085）+ dance1_100s_20s_gfix.npz（c17ed1fc） |
| 期望 motion_ends | [999 1999 2999]（共 2999 帧） |
| 主探针 | dance1 40–60 s（w040，a4f0f34a）——两臂都没训过 |
| 自检 | near：w020、w060；far：w000、w100（各 5 种子 101–105） |
| 旁证 | fight1 S3 120–140 s（held-out，5 种子） |
| 评估 | MUJOCO_GL=egl scripts/eval_tracking.py --max-steps 0，99 步 × 999 帧；不做扰动 |
| 参考点 | M4 / LAB27 取 LAB28 run，LAB30 取 LAB30 run（同协议同种子） |

---

## 2 七步（照着做，一次跑完；训练可中断续训）

### 步骤 0：开工核对（约 1 分钟）

```bash
cd ~/embodiedAI/supermimic-replica/ai-ws/supermimic-dsh
git status --porcelain
git log --oneline -1
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv
sha256sum scratch/model_49999.pt
ls -1 data/processed/dance1_000s_20s_gfix.npz data/processed/dance1_020s_20s_gfix.npz data/processed/dance1_040s_20s_gfix.npz data/processed/dance1_060s_20s_gfix.npz data/processed/dance1_100s_20s_gfix.npz data/processed/fight1_s3_000s_20s.npz
```

预期：git 干净、最新提交是 LAB31 工具那条（feat(lab31)…）、GPU 显存已用 < 1 GB、warm start sha 以 **f1bc404f** 开头、6 个 npz 都存在。

**自检**：sha 不是 f1bc404f 开头 → 停，别训（热启动错了会毁掉可比性）。

### 步骤 1：先写预测（约 3 分钟）

打开 docs/learning/LAB31-prediction.md，在每题下面的「你的答案」写一行再往下。**先写再看结果**，否则这一轮的训练就白跑了。

### 步骤 2：建本次 run 目录（约 1 分钟）

```bash
cd ~/embodiedAI/supermimic-replica/ai-ws/supermimic-dsh
RUN=runs/20261129-002-lab31-nearfar
mkdir -p "$RUN"
cat > "$RUN/README.md" <<'EOF'
# LAB31 near vs far（固定 3 段，只改离留出窗的距离）

- 目的：分离「内容邻接」与「片段数」。两臂都 3 段，都留出 dance1 40–60 s。
- near = fight1 + dance1 20–40 s + 60–80 s；far = fight1 + dance1 0–20 s + 100–120 s。
- 假设：near 在主探针上明显高于 far（(N)），否则是片段数/多样性（(F)）。
- 配置：3000 iter、4096 envs、seed 0、热启动 model_49999（f1bc404f…f22319），终点 iter 52998。
- 主探针：w040 × 种子 101–110；自检×5；heldout×5 → 每臂 25 次。
- 结果：（跑完填）
EOF
ls "$RUN"
```

**自检**：**必须**看到 `ls "$RUN"` 只列出 `README.md`。如果列出了 50 多个目录，说明 `RUN` 被设成了 `runs` 本身——立刻停，删掉误写的 README 再重来。

> 不要写 `runs/<日期>-001-…` 这种带尖括号的路径：尖括号在 bash 里是重定向，会把路径拆坏。

### 步骤 3：build（检查输入，约 10 秒）

```bash
cd ~/embodiedAI/supermimic-replica/ai-ws/supermimic-dsh
RUN=runs/20261129-002-lab31-nearfar
LAB31_RUN="$RUN" bash scripts/lab31_nearfar.sh build
```

预期：打印 6 个 dance1 窗口的 sha 前 8 位（a5961085/3d19b4ea/a4f0f34a/5dbd4a04/6b34de8c/c17ed1fc），然后打印两臂的片段列表，最后一行「两臂都留出：dance1 40–60 s（w040）」。

### 步骤 4：训练（≈2 h 40 – 3 h，可中断续训）

```bash
cd ~/embodiedAI/supermimic-replica/ai-ws/supermimic-dsh
RUN=runs/20261129-002-lab31-nearfar
LAB31_RUN="$RUN" bash scripts/lab31_nearfar.sh train > "$RUN/train.log" 2>&1
echo EXIT=$?
tail -20 "$RUN/train.log"
```

两个臂**串行**：先 near，再 far。想边跑边看进度，另开一个终端：

```bash
cd ~/embodiedAI/supermimic-replica/ai-ws/supermimic-dsh
RUN=runs/20261129-002-lab31-nearfar
tail -f "$RUN/train.log"
```

**中断了怎么办**：直接重跑步骤 4 的同一条命令。脚本会从 `<run>/arms/<臂>/logs/…/model_*.pt` 里找最新 ckpt，续训到 52998；已经到位的臂会打印「无需再训」并跳过。

**训练完成后核对**（这一步不做，后面的数字都不可信）：

```bash
cd ~/embodiedAI/supermimic-replica/ai-ws/supermimic-dsh
RUN=runs/20261129-002-lab31-nearfar
LAB31_RUN="$RUN" bash scripts/lab31_nearfar.sh status
for arm in near far; do
  echo "== $arm"
  P=$(ls -d "$RUN"/arms/$arm/logs/g1_tracking/*/params | grep -v pretrained)
  grep -n 'motion_file' "$P/env.yaml"
  grep -n 'num_envs\|max_iterations' "$P/env.yaml" "$P/agent.yaml" | head -4
  environment/.venv/bin/python - <<PY
import json, numpy as np
b = "$RUN/arms/$arm/motion_packed/"
print("ends", np.load(b + "motion_ends.npy").tolist())
print("names", json.load(open(b + "motion_names.json")))
PY
done
```

预期：两臂 ckpt_iter 都是 **52998**；near 的 names = fight1_s3_000s_20s / dance1_020s_20s_gfix / dance1_060s_20s_gfix；far = fight1_s3_000s_20s / dance1_000s_20s_gfix / dance1_100s_20s_gfix；ends 都是 [999 1999 2999]；num_envs 4096；max_iterations 3000。

### 步骤 5：评估（≈31 分钟）

```bash
cd ~/embodiedAI/supermimic-replica/ai-ws/supermimic-dsh
RUN=runs/20261129-002-lab31-nearfar
LAB31_RUN="$RUN" bash scripts/lab31_nearfar.sh eval 2>&1 | tee "$RUN/eval.log"
```

50 次，逐格打印 `near/w040/seed101` 这样的行；已有 summary.json 的格会打印 skip（断了重跑就是续跑）。

### 步骤 6：出表、按顺序读数（约 2 分钟）

```bash
cd ~/embodiedAI/supermimic-replica/ai-ws/supermimic-dsh
RUN=runs/20261129-002-lab31-nearfar
environment/.venv/bin/python scripts/lab31_report.py --run "$RUN" --figure \
  --title "LAB31 near vs far (3 clips each, held-out dance1 40-60 s)"
cat "$RUN/lab31_nearfar.md"
ls -l outputs/figures/lab31_nearfar.png
```

**读数顺序**（别跳）：

1. 先看「自检门」：两臂在自己训过的窗口上都 ≥ 0.95 吗？FAIL 就停。
2. 再看主探针表：near / far 的 w040 完成度与 n（n 必须都是 10）。
3. 看 Δ（near − far）与判定标签 (N)/(F)/(X)/(M)。
4. 看 MPKPE：两臂**同协议**，可以横向比；但别拿 LAB27 的 13.3 cm 跟它们比——LAB27 只活了 54 帧，误差是在「活着的短窗口」上算的（D42 决定 2）。
5. 最后看自检窗口与 heldout 的精度，判断「完成度高」是不是又一次「不终止但不准」。

### 步骤 7：填 README、同步文档、提交（约 15 分钟）

1. 把结果填进 `$RUN/README.md`：时间线、两臂主探针表、判定、精度、判读 5 条、局限、文件清单。
2. 八处文档同步（照 HANDOFF §8）：
   - docs/REPORT.md 新增 §2.5.25
   - docs/DECISIONS.md 新增 D47
   - docs/STATE.md 头部日期/阶段 + 末尾新节
   - docs/PLAN.md 把 LAB31 勾上 + 实测
   - docs/ARTIFACT_INDEX.md 新增「2026-11-29（LAB31 near vs far）」
   - README.md 结果表新增一行
   - docs/learning/LAB31-nearfar.md 的 §7 填实测
   - docs/handoffs/HANDOFF.md（只本地）更新最新提交与进展
3. 提交并推送：

```bash
cd ~/embodiedAI/supermimic-replica/ai-ws/supermimic-dsh
git add -A
git status --short
git commit -m "feat(lab31): near vs far 等数量对照——固定 3 段只改距离（N/F/X/M）"
cat > /tmp/push_lab31.sh <<'EOF'
cd ~/embodiedAI/supermimic-replica/ai-ws/supermimic-dsh
GIT_TERMINAL_PROMPT=0 git -c 'credential.helper=!"/mnt/c/Program Files/Git/mingw64/bin/git-credential-manager.exe"' push origin main
EOF
bash /tmp/push_lab31.sh
```

---

## 3 通过判定（8 条，全过才算这一轮做完）

1. 两臂 ckpt 的 iter 都是 52998，且 `motion_ends` 都是 [999 1999 2999]，names 与设计一致。
2. 两臂 num_envs = 4096、max_iterations = 3000、agent seed = 0（params/*.yaml 可查）。
3. 50 个 summary.json 齐全（每臂 w040×10、自检 2 窗×5、heldout×5），且 checkpoint 字段都指向本轮 ckpt。
4. 自检门 PASS：两臂在两个训练过的 dance 窗上 ≥ 0.95。
5. 主探针 n = 10/臂，写出完成度、MPKPE、root。
6. 明确给出 (N)/(F)/(X)/(M) 标签 + Δ 数值 + 判据引用。
7. 结论里写了「完成度只反映 20 s 内不终止；终止只看 z」与「单训练 seed」两条限制。
8. 八处文档同步、README 填全、提交已 push（git status 干净）。

---

## 4 常见问题

| 现象 | 原因 | 处理 |
|---|---|---|
| `[ERR] RUN 不能是 runs 本身` | RUN 设成了 runs | 用步骤 2 的完整目录名 |
| `[ERR] 找不到 near 的 ckpt` | 训练没跑或跑在别的 run | 先跑 train，或确认 LAB31_RUN 一致 |
| `[ERR] ckpt 只到 iter 50001…` | 训练被中断后只做了冒烟 | 重跑 train（自动续训） |
| OOM / CUDA out of memory | 4096 envs 在 6 GB 上满载 | 关掉浏览器/其他 CUDA 进程；不要减小 envs（会破坏可比性） |
| 某格一直 skip | 已有 summary.json | 想重跑就 `LAB31_FORCE=1` 再跑 eval |
| 判定显示 `(无效)` | 自检门 FAIL | 先看该臂训练窗的 summary.json，别解读主探针 |
| 推送报 `could not read Username` | credential helper 没被单引号包住 | 用步骤 7 的脚本文件推送 |
| `Command python not found` | 系统没有 python 这个别名 | 核对协议时用 `environment/.venv/bin/python`（步骤 4 末尾那段已改好） |

---

## 5 五个坑

1. **把 in-sample 当泛化**：自检窗 0.999 只说明「记住了训过的段」，主探针才是结论。
2. **完成度饱和就收工**：本项目终止只约束 z 方向 ±0.25 m，水平漂 20 cm 不终止；必须同时看 MPKPE/root（LAB30 就是 0.999 + 20.8 cm）。
3. **拿不同存活长度的 MPKPE 互比**：LAB27 的 13.3 cm 只覆盖 54 帧，不能和 near/far 并列。
4. **两臂并行训练**：6 GB 显存会 OOM；串行跑，续训靠重跑同一条命令。
5. **用 `tee` 把训练日志打到终端**：train.log 几百 MB，会卡住终端；训练重定向到文件，另开窗口 `tail -f`。

---

## 6 分支预案

| 实测 | 下一步 |
|---|---|
| (N) near 高、far 塌 | 已证明邻接；下一步 LAB32 做「邻接强度」：near 换成 40–60 s 两侧各 10 s 重叠的窗口（需要新切 30–50/50–70 s），或直接训练 w040 看上限 |
| (F) 两臂都 0.999 | 已证明片段数是主因；下一步做 2/3/5 段的「段数曲线」，并加训练 seed 1 验证不是 seed 0 的运气 |
| (X) 两臂都塌 | 3 段（2999 帧）不够；下一步把两臂各自扩到 5 段（保留 far 的远距离），分离「帧数」与「邻接」 |
| (M) 中间态 | 加第三臂：fight1 + w020 + w100（一近一远），看是否线性插值 |
| 自检 FAIL | 停，不解读主探针；先查 ckpt/params/评估命令 |

---

## 7 结果（2026-11-30 实测）

### 7.1 时间与成本

| 阶段 | 实测 |
|---|---|
| near 训练 | 1 h 33 min 14 s |
| far 训练 | 1 h 33 min 02 s |
| 打包间隔 | ≈2 min |
| 评估 50 次 | ≈30 min（38.8 s/次，脚本自报 1938 s） |
| 合计 | **≈3 h 38 min** |

### 7.2 协议核对

- 两臂 ckpt 都是 model_52998.pt：near sha 827a48d9…1207389、far d5a468dd…78e1ca35。
- 两臂 motion_ends 都是 [999 1999 2999]，names 与设计一致；num_envs 4096、max_iterations 3000、agent seed 0。
- 50 个 summary.json 的 checkpoint 字段都指向本臂 ckpt；fall_detected 全 false。

### 7.3 主探针（dance1 40–60 s，两臂都没训过）

| 策略 | 训练片段 | 完成度 | n | MPKPE (cm) |
|---|---|---|---|---|
| M4 | fight1 | 0.115 | 10 | 24.6 |
| LAB27 | fight1 + w000 | 0.054 | 10 | 13.3（只活 54 帧） |
| near | fight1 + w020 + w060 | **0.999** | 10 | 19.1 |
| far | fight1 + w000 + w100 | **0.999** | 10 | 20.9 |
| LAB30 | 5 段 | 0.999 | 10 | 20.8 |

Δ = 0.000；10/10 的 CP 95% 下界 0.6915；自检门 PASS。

### 7.4 精度审计（同视界）

- w040：MPKPE 19.1 / 20.9 cm、root 17.9 / 20.2；前 200 帧 14.9 / 15.2 → 自检窗（6.6–11.6）的 2–3 倍。
- held-out fight1：near 0.071（15 帧）、far 0.109（104 帧）；按种子配对同视界 15–17 帧，MPKPE 7.0 vs 5.9（只作观察）。

### 7.5 判定：属于 (F)

两臂都 0.999、Δ = 0.000 → **3 段就够，邻接无关**；LAB27 的 2 段 0.054 → far 3 段 0.999，而 far 多出的 w100 离 w040 有 40 s → **2 → 3 段是阈值**。完成度在 3 段就到顶，但精度只有自检窗的 1/2–1/3 → 第三次出现「不终止但不准」。

### 7.6 下一步

- 要分辨「帧数 vs 段数」：LAB32 = 2 段但其中一段 40 s（≈3000 帧）vs 3 段 2999 帧，成本 ≈1 h 50。
- 数据侧可以停：20 s 网格已到底，继续加密窗口不再提供新信息。
