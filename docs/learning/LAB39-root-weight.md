# LAB39 —— 协议回归：把 `motion_global_root_pos` 权重恢复到 M4 的 1.5

> 这一格回答：**「far 臂 0.5 的全局根位置奖励权重」是不是 QC@20 上不去的一部分原因？**
> 它同时是一次**协议回归**：LAB27 起所有多片段臂都悄悄用了 mjlab 默认 0.5，而 M4 是 1.5。
> 成本：训练 ≈1 h 40 + 评估 ≈25 min，合计约 2 h 05；不需要新数据、不改冻结协议。

## 1. 为什么开这一格（发现与证据）

2026-12-02 收尾核对 env.yaml 时发现一处**协议漂移**：

- M4（交付基线之一）的 `runs/20261117-001-m4-w15-finetune/logs/g1_tracking/2026-11-17_09-25-17_m4-w15/params/env.yaml` 第 947 行：
  `motion_global_root_pos` 的 `weight: 1.5`。
- LAB31 far 的 `runs/20261129-002-lab31-nearfar/arms/far/logs/g1_tracking/*/params/env.yaml`：同一个键是 `weight: 0.5`。
- 两者 env.yaml 的逐行 diff **只有两处**：这一行的 1.5 → 0.5，以及 `motion_file`（单文件 → packed 目录）。
- 原因：多片段训练脚本 `scripts/lab27_multiclip_train.py` 从来没有把这一项传进去，于是落在 mjlab 默认值 0.5 上
  （默认值在 `repos/mjlab_research/src/mjlab/tasks/tracking/tracking_env_cfg.py:212`）。
- 已逐一核对 LAB27 / LAB30 / LAB32 / LAB34 / LAB35 / LAB36 / LAB37 / LAB38 的 env.yaml，全部是 0.5。

这意味着文档里「其余全同 M4」的说法（约 20 处）都少了这一项；**凡是对 M4 的横向对比都混入了奖励权重差**。
反过来说，以下对比是**不受影响**的（两臂都是 0.5）：

| 对比 | 是否受权重漂移影响 |
| --- | --- |
| near vs far（LAB31） | 不受影响 |
| two vs 3 段（LAB32） | 不受影响 |
| LAB34 / 35 / 36 / 37 各自 vs far | 不受影响（自检门与内部对照） |
| far seed 0 vs seed 1（LAB38） | 不受影响（同一 0.5 配方，只换 seed） |
| LAB27 / 29 / 30 / 33 vs **M4** | **受影响**：M4 1.5、多片段 0.5 |

所以这一格只做一件事：**把 far 的这一项恢复成 1.5，其他逐行不动**，看 w040 的 QC@20 有没有变化。

## 2. 设计与成本

| 项 | 值 |
| --- | --- |
| 臂名 | `far15`（runs/20261202-004-lab39-root-w15/arms/far15） |
| 数据 | fight1 S3 0–20 s + dance1 0–20 s gfix + dance1 100–120 s gfix（3 段 / 2999 帧，**与 LAB31 far 完全相同**） |
| 训练 | 3000 iter × 4096 envs，agent seed **0**，热启动 `scratch/model_49999.pt`，终点 iter 52998 |
| 奖励 | **唯一改动**：`motion_global_root_pos.weight` 0.5 → **1.5**；其余 rewards 项逐行同 far |
| 终止 / 事件 | 与 far 逐行相同（time_out / motion_end / anchor_pos / anchor_ori / ee_body_pos；无 error_budget） |
| 评估 | w040 × 种子 101–110；w000 / w100 × 101–105；held-out fight1 120–140 s × 101–105（共 25 次） |
| 主尺 | QC@20 + TTFB@20 + 完成度，MPKPE / root 辅助（D49） |
| 成本 | 训练 ≈1 h 40（3000 × ≈1.9 s/iter）+ 评估 ≈25 min，合计约 **2 h 05** |

## 3. 预注册判据（跑之前写死，跑完不改）

观测 = w040 × 101–110 的 QC@20 均值；参照 = far seed 0 的 0.491、seed 1 的 0.454，以及两 seed 的**逐种子最高值 0.618**。

| 判定 | 条件 | 含义 |
| --- | --- | --- |
| 门 | w000 / w100 完成度 ≥ 0.95 且 w100 QC@20 ≥ 0.60，且 w040 完成度 ≥ 0.90 | 不过 → **(X)**，先查协议 |
| **(A)** | QC@20 ≥ **0.62** | 跨过 far 两 seed 的逐种子上限 → 恢复 1.5 确实更好，漂移是精度损失的原因之一 |
| **(B)** | **0.52 ≤ QC@20 < 0.62** | 方向对但不够：权重是部分原因 |
| **(C)** | QC@20 < **0.52** | 与 far 同量级：0.5 / 1.5 不是精度主因，文档只补记漂移 |

为什么阈值取 0.62 而不是 0.60：LAB33 的预注册线 0.60 是「够不够好」，这一格要问的是「比 far 更好吗」，
far 两 seed 的逐种子最高值已经是 0.618，所以必须跨过它才算真的更好。

## 4. 逐步命令（照抄，路径已写死）

所有命令都在项目根目录执行：

```bash
cd ~/embodiedAI/supermimic-replica/ai-ws/supermimic-dsh
```

### 第 1 步：确认 GPU 空闲、数据与热启动在位（约 1 分钟）

```bash
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
LAB39_RUN=runs/20261202-004-lab39-root-w15 bash scripts/lab39_protocol.sh build
```

**预期**（我已用临时目录跑过这条，输出长这样）：

```
[lab39] 数据（逐段 sha）：
[lab39]   965f2c4b  data/processed/fight1_s3_000s_20s.npz
[lab39]   a5961085  data/processed/dance1_000s_20s_gfix.npz
[lab39]   c17ed1fc  data/processed/dance1_100s_20s_gfix.npz
[lab39]   a4f0f34a  data/processed/dance1_040s_20s_gfix.npz
[lab39]   4aac9984  data/processed/fight1_s3_120s_20s.npz
[lab39] 热启动 sha f1bc404f
[lab39] 本格唯一改动：motion_global_root_pos.weight 0.5 到 1.5
[lab39] 证据 1（M4）：    weight: 1.5
[lab39] 证据 2（far）：    weight: 0.5
[lab39] far 的 packed 参照 sha：ef17613d  joint_pos.npy
[lab39] far 的 packed 参照 sha：9f00204a  joint_vel.npy
[lab39] far 的 packed 参照 sha：843f0482  motion_ends.npy
[lab39] 已写 runs/20261202-004-lab39-root-w15/README.md（结果节待判分时填）
```

自检：证据 1 必须是 1.5、证据 2 必须是 0.5；三个 packed sha 记下来，评估后协议核验会再比一次。

### 第 2 步：训练（约 1 h 40，放后台）

```bash
nohup env LAB39_RUN=runs/20261202-004-lab39-root-w15 bash scripts/lab39_protocol.sh train \
  > runs/20261202-004-lab39-root-w15/train.out 2>&1 &
```

**每 10–15 分钟看一次**（不是每秒轮询）：

```bash
tail -3 runs/20261202-004-lab39-root-w15/train.out
tail -2 runs/20261202-004-lab39-root-w15/train.log
LAB39_RUN=runs/20261202-004-lab39-root-w15 bash scripts/lab39_protocol.sh status
```

**预期**：

- `train.out` 里出现 `[lab27] rewards.motion_global_root_pos.weight = 1.5（覆盖；默认 0.5）`；
- `train.log` 的 Iteration time 稳定在 1.8–2.0 s，3000 iter 总墙钟 1 h 35–1 h 45；
- `status` 的 `ckpt_iter` 逐步涨到 52998、`w040_reps=0`；
- 训练末尾会打印 `权重核验（env.yaml）：    weight: 1.5` 和 `seed 核验：seed: 0`。

自检：单 iter 时间如果 > 3 s 或 GPU 同时有别的任务，立刻停掉重来（B 卡 6 GB 必须串行）。

### 第 3 步：评估（约 25 分钟）

```bash
LAB39_RUN=runs/20261202-004-lab39-root-w15 bash scripts/lab39_protocol.sh eval
```

**预期**：先打印 ckpt 路径、iter 52998 与完整 sha（=524 位十六进制），然后 25 行 `w040/seed101` 这类进度；
全部完成后 25 个 `summary.json`：

```bash
find runs/20261202-004-lab39-root-w15/eval/far15 -name summary.json | wc -l
```

自检：必须输出 25。中断了直接重跑同一条命令（已有 summary.json 的会自动 skip）。

### 第 4 步：判分与出图（约 1 分钟）

```bash
LAB39_RUN=runs/20261202-004-lab39-root-w15 bash scripts/lab39_protocol.sh report
```

**预期**：先打印 6 行协议核验（应为 PASS），再打印 4 张表 + 一行判定：

```
[lab39] 协议核验：PASS
  - env.yaml seed=0（应 0）=True
  - terminations 与 far 逐行相同=True
  - rewards 子块集合相同=True
  - rewards 逐行相同（权重归一后）=True
  - motion_global_root_pos.weight：本臂 1.5 / far 0.5（应 1.5 / 0.5）=True
  - motion_packed：joint_pos.npy ef17613d =far；...
...
[lab39] 判定 (A/B/C/X)：...
[lab39] 图：runs/20261202-004-lab39-root-w15/lab39_quality.png
```

自检：协议核验里如果 `weight` 那行是 False，说明训练时覆盖没生效（回到第 2 步看 train.out 第一行），
**不要**继续判分；如果 packed sha 与 far 不一致，说明数据被打包错。

### 第 5 步：把结果贴回来

把 `lab39_quality.md` 整段（或 `report` 的完整 stdout，含协议核验 6 行 + 4 张表 + 判定行）贴回对话，
再把 `runs/20261202-004-lab39-root-w15/README.md` 第 4 节填上主表。剩下判分、D55、八处同步我来做。

## 5. 常见问题排查

| 现象 | 原因 / 处理 |
| --- | --- |
| `build` 报「缺数据 data/processed/dance1_100_20s_gfix.npz」 | 先跑 LAB27/31 的 build 生成 dance1 窗口（那次已经跑过，正常不会缺） |
| `train` 一启动就 OOM | 6 GB 上有别的进程：`nvidia-smi` 看是谁，等它退出再跑；不要改 envs 数（会改协议） |
| `train.out` 里没有 `weight = 1.5` 那行 | 说明 `--root-weight` 没传进去：确认命令里的 `bash scripts/lab39_protocol.sh train` 没被旧脚本替代 |
| `ckpt 只到 iter ...（< 52998）` | 训练被打断：直接重跑 train（脚本 `--resume` 会续；若已到 52998 则跳过） |
| `eval` 某行 `[ERR]` | 看对应 `eval/.../eval.log` 末尾；常见是显存瞬时不足，单独重跑那一个 seed |
| `report` 协议 FAIL、`weight 0.5 / 0.5` | 覆盖没生效：这一步的产物不能判分，重训 |
| `report` 判 (X) 且自检门不过 | 先看 w100 的完成度 / QC@20；若是 `ee_body_pos` 早死，记录首次终止时间，不要改判据 |
| 图里 far s1 的线缺几个点 | far s1 只有 101–110 的 w040；缺的点就是没跑，不是错误 |

## 6. 「做完了」的判定标准

1. `train.out` 有 `[lab27] rewards.motion_global_root_pos.weight = 1.5（覆盖；默认 0.5）`，且 env.yaml 里 `weight: 1.5`、`seed: 0`；
2. ckpt 到 iter 52998，并记下 sha 前 8 位（写进 README 第 6 节）；
3. `find runs/20261202-004-lab39-root-w15/eval/far15 -name summary.json | wc -l` 输出 **25**；
4. `lab39_quality.md` 已生成，协议核验 **PASS** 六行齐全；
5. 判定行是 (A)/(B)/(C)/(X) 之一（(X) 也要如实记录，不许改判据重跑凑结果）。

## 7. 结果记录（2026-12-02 跑完，判定 X）

- 训练墙钟：**6196 s（1:43:16）**、均值 2.07 s/iter（首 iter 8.11 s）；ckpt `model_52998.pt` sha **b5652e9b…**
- 主表：

| 臂 | 完成度 | QC@15 | **QC@20** | QC@25 | TTFB@20 (s) | 存活 (s) | MPKPE | root |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| far（0.5） | 0.999 | 0.266 | **0.491** | 0.705 | 1.68 | 19.96 | 20.9 | 20.2 |
| far_s1（0.5） | 0.800 | 0.371 | **0.454** | 0.518 | 4.28 | 14.37 | 18.3 | 17.0 |
| **far15（1.5）** | **0.627** | 0.232 | **0.311** | 0.361 | 3.74 | 10.76 | 20.4 | 18.7 |
| Δ（far15−far s0） | **−0.372** | −0.034 | **−0.180** | −0.344 | +2.06 | −9.20 | −0.5 | −1.5 |

- 逐种子：3 个干净（101/104/108，QC@20 0.581–0.627）；**7 个在 6.0 s（步 301–304）被 `ee_body_pos` 终止**，reset 后 6.1 s 复发，`pelvis_z_min` 0.612–0.625 m（非摔倒）；far 0/10、far_s1 4/10
- 自检门：w000 **0.999 / 0.998**、w100 **0.999 / 0.948**（far 0.844）；held-out 0.112 / 0.083（MPKPE 14.3 vs far 19.9，但存活仍 2 s）
- 判定：**(X)** —— 预注册门「w040 完成度 ≥0.90」未过（0.627）；QC@20 0.311 也低于 (C) 线 0.52

### 7.1 讲评（这一格教了什么）

1. **权重确实是杠杆，但不是解锁**：w100 的 QC@20 0.844 → 0.948、MPKPE 11.6 → 7.0，干净 w040 种子 0.581–0.627，说明全局根项在压漂移；可一旦 7/10 种子在 6.0 s 撞腕 z，整段平均就把收益吃光。
2. **同一条悬崖**：LAB38 是 4/10、far 是 0/10、本格是 7/10，都发生在 6.0 s 的 `ee_body_pos`；参考在 5.82 s 的最快帧（13.67 rad/s）就是 LAB36 的 frame 291。
3. **「协议漂移」不等于「精度差距的原因」**：0.5 vs 1.5 是真实存在的差异，但恢复 1.5 没有提高 w040 完成度（0.999 → 0.627），所以不能把 0.49 归给权重。
4. **单 seed 边界**：0.5 自身两 seed 的悬崖率就跨 0/10–4/10，7/10 只能算方向一致，不能定量。

### 7.2 这一格之后

1. 1.5 **不采纳**；交付保持 far 的 0.5 两 seed（0.999 / 0.491、0.800 / 0.454）。
2. 奖励 / 协议侧不再开第六个权重实验：LAB34 X → LAB35 X → LAB36 C → LAB37 X → LAB39 X，全部被同一条腕 z 终止线吸收。
3. 若用户指定，唯一未测的是终止线本身（放宽 `ee_body_pos` 或只对脚）；它会改交付口径，必须单独预注册、单独成 lab。
