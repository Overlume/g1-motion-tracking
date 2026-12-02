# LAB38 far 第二训练 seed：seed 0 → 1（统计加固）

> 归属：交付前的统计加固。零新数据、一臂训练（≈1 h 35）+ 25 次评估（≈20 min）。数据侧（D48）与奖励侧（D53）都已关门，这一格不是找更好的策略，而是回答：**far 基线的 0.999 / 0.491 有多稳？**

## 0 这一格要回答什么

### 0.1 已知（LAB31 → LAB37，D47 → D53）

| 事实 | 数字 | 出处 |
|---|---|---|
| far 臂 = 当前交付基线 | w040 完成度 **0.999**、QC@20 **0.491**、TTFB@20 1.68 s、MPKPE 20.9 / root 20.2 cm | LAB31 / D47，LAB33 / D49 复核 |
| 数据侧已关门 | 2 段 2999 帧只有 0.302；3 段是阈值，邻接无关 | LAB32 / D48 |
| 奖励侧已关门 | 硬终止 (X) → mpkpe 奖励 (X) → +ee-z max (C) → 权重 4.0 (X) | LAB34–LAB37 / D50–D53 |
| 完成度会饱和但精度不会 | 六臂里完成度 0.999 的三臂 QC@20 = 0.589 / 0.491 / 0.605 | LAB33 / D49 |

**但以上全部是 agent seed 0 的一次训练。** 所有「far 可交付」的引用都建立在同一个 seed 上，没有误差棒。

### 0.2 这一格的问题

同数据、同奖励、同终止项、同迭代数、同 25 次评估，只把 **agent seed 0 → 1**：w040 的完成度还能 ≥0.90 吗？QC@20 与 0.491 的差（|Δ|）落在什么量级？

### 0.3 做法（单因素）

| 项 | far（基线，LAB31） | far_s1（本格） |
|---|---|---|
| 数据 | fight1 S3 0–20 s + dance1 0–20 s + dance1 100–120 s（3 段 / 2999 帧） | **相同** |
| 训练 | 3000 iter × 4096 envs × **seed 0**，热启动 `scratch/model_49999.pt`，终点 52998 | **只把 seed 改成 1** |
| 奖励 / 终止 / 事件 | M4 默认（无 mpkpe_l1 / 无 ee_z_l1 / 无 error_budget） | **相同** |
| 评估 | w040 × 101–110、w000/w100 × 101–105、held-out × 101–105 | **相同** |
| 主尺 | 完成度 + QC@20 + TTFB@20（D49） | **相同** |

### 0.4 为什么这格值得跑（而不是直接交付）

1. **交付基线必须带误差棒。** 单 seed 的「0.999 / 0.491」不能回答「换个人复现会不会差 0.1」；第二 seed 是成本最低的加固。
2. **QC@20 本来就有种子间波动。** LAB33 里 near − far 的逐种子配对差是 +0.042…+0.175（10/10），说明 0.49 附近的单 seed 数字不稳；若 |Δ| 到 0.15，报告里必须写成区间而不是点。
3. **这格不改任何机制**，所以结果只有两种读法：可复现（加固完成）或不可复现（说明 QC@20 的绝对值要降级为区间，但基线仍可用）。两种都是交付需要的信息。

## 1 预注册判据（先写死，跑完不许改）

主探针 w040 × 种子 101–110（与 far 逐种子配对）。**先自检门，再判 Δ**：

| 标签 | 条件 | 读法 |
|---|---|---|
| **(X)** | w000/w100 完成度 < 0.95，或 w100 QC@20 < 0.60，或 w040 完成度 < 0.90 | 第二 seed 没复现基线，先查协议 / 训练是否正常 |
| **(A)** | 完成度 ≥ 0.90 且 \|ΔQC@20\| ≤ 0.10 | 可复现，0.999 / 0.491 可作为点估计引用 |
| **(B)** | 完成度 ≥ 0.90 且 0.10 < \|ΔQC@20\| ≤ 0.15 | 基本可复现，QC@20 应写成区间 |
| **(C)** | 完成度 ≥ 0.90 且 \|ΔQC@20\| > 0.15 | 单 seed 结论不稳，QC@20 必须写成区间、不能用 0.491 当点估计 |

参照（seed 0）：w040 0.999 / **0.491** / TTFB 1.68 s；w000 0.999 / 0.998；w100 0.999 / 0.844；held-out 0.109 / 0.055。

## 2 步骤（照抄，编号写死）

> 都在项目根目录 `~/embodiedAI/supermimic-replica/ai-ws/supermimic-dsh` 下执行。GPU 6 GB，训练期间不要同时跑别的 GPU 任务。RUN 写死为 `runs/20261202-003-lab38-far-s1`（跨天开跑只许改日期编号，序号 003 与 lab38 名字不变）。

### 2.1 进目录、定 RUN（30 秒）

```bash
cd ~/embodiedAI/supermimic-replica/ai-ws/supermimic-dsh
git log --oneline -1
git status --porcelain
export LAB38_RUN=runs/20261202-003-lab38-far-s1
echo "$LAB38_RUN"
```

预期：`git log` 顶部是 LAB38 工具那条提交；`git status` 为空；`echo` 打出 `runs/20261202-003-lab38-far-s1`。

### 2.2 build（10 秒，不占 GPU）

```bash
bash scripts/lab38_seed.sh build
```

预期：打印 5 个数据文件 sha（fight1 965f2c4b、dance1 000s a5961085、dance1 100s c17ed1fc、w040 a4f0f34a、held-out 4aac9984）、热启动 sha f1bc404f、far 的 packed 参照 sha（joint_pos ef17613d / joint_vel 9f00204a / motion_ends 843f0482），并写 `README.md`。

### 2.3 train（≈1 h 35，可中断续训）

```bash
bash scripts/lab38_seed.sh train
```

预期：`MotionLoader` 打包 3 段 / 2999 帧；3–5 分钟后开始出 `Iteration`；结束时打印训练墙钟与 `seed 核验：seed: 1`。中断就重跑同一条命令（会从最新 ckpt 续训到 52998）。

### 2.4 eval（25 次，≈20 min，占 GPU）

```bash
bash scripts/lab38_seed.sh eval
```

预期：ckpt 行打印 `iter 52998` 与 sha；w040 10 次 + w000/w100/held-out 各 5 次；结尾打印评估墙钟。

### 2.5 report（<1 min）

```bash
bash scripts/lab38_seed.sh report
```

预期：先打印协议核验（seed=1、terminations 与 far 逐行相同、rewards 无新增项、packed 三件 sha 与 far 一致），再打印主表 / 自检 / 逐种子 / 判定，生成 `lab38_quality.md|json|png`。

### 2.6 填 README 并交回（5 min）

把 `lab38_quality.md` 的主表、判定、协议核验三块贴进 `README.md` 的第 4/5 节；然后把 `README.md` 与 `lab38_quality.json` 的内容贴回对话。

## 3 每步自检

| 步骤 | 看什么 | 不对怎么办 |
|---|---|---|
| 2.1 | HEAD 是 LAB38 工具提交、工作树干净 | 有未提交改动先停下报告，不要带着脏树开训 |
| 2.2 | 5 个 sha 与给的一致；热启动 f1bc404f | 不一致就停下报告（数据被改过 / 拿错文件） |
| 2.3 | 日志有 `seed=1`、`iters=3000 envs=4096`；env.yaml 顶层 `seed: 1` | 出现 `seed=0` 立刻停（协议破了，重跑） |
| 2.3 | 训练结束 ckpt 是 `model_52998.pt` | 只到 5xxxx 就是没跑满，重跑 train 续训 |
| 2.4 | 25 个 `summary.json`；w040 有 10 个种子 | 缺的单独补：`LAB38_FORCE=1` 重跑 eval 会重算全部，别乱用 |
| 2.5 | 协议核验全 True | 任一 False 就停：说明不只改了 seed，先查清楚 |
| 2.5 | `lab38_quality.md` 有判定行 | 缺 far 基线就是路径问题，报错贴回来 |

## 4 判分规则

- 判定只看 **w040 × 101–110** 的完成度与 QC@20 配对差；w000 / w100 只作自检门；held-out 只作旁观。
- 完成度与 QC@20 的口径同 LAB33（D49）：QC 的分母是整段步数，终止后的步不进分子；TTFB 从 reset 起算。
- 引用第二 seed 的数字时必须带 N（10 种子）、配对方式（逐种子）、以及 |Δ| 与判据标签。
- 用户未答预测题时，只给参考回答，不判分。

## 5 常见问题

**Q：训练日志里 seed 是 1，但 env.yaml 里还是 0？**
A：env.yaml 的顶层 `seed:` 是 agent seed 的快照；若还是 0，说明训练脚本没收到 `--seed 1`（检查 2.3 命令）。

**Q：report 报「找不到 far 的 env.yaml，无法对比」？**
A：基线目录被挪了或没拉全；`runs/20261129-002-lab31-nearfar/arms/far/` 必须存在。

**Q：packed sha 与 far 不一致？**
A：片段顺序或文件变了（顺序是 fight1 → dance1 0–20 → dance1 100–120）。不一致就不是单因素，停下报告。

**Q：w040 完成度 0.9x 但 QC@20 只有 0.35？**
A：这正是本格要量化的种子间波动；不要重训，按判据判 (B)/(C) 并如实写区间。

## 6 五个坑

1. **别用 `LAB38_FORCE=1` 重跑全部 eval**：25 次约 20 min，且会覆盖已有 summary；只补缺失的种子。
2. **别改评估种子**：101–110 / 101–105 与 far 逐种子配对，换了就没法配对。
3. **别在训练时开第二个 GPU 任务**：6 GB 会 OOM，Lab 前面已经踩过。
4. **`train.log` 不入库**（.gitignore），交回时贴关键行即可。
5. **第二 seed 不是「再训一次碰运气」**：它只回答可复现性；如果 (C)，结论是 QC@20 写成区间，不是换 seed 重跑直到好看。

## 7 实测（待填）

（跑完后把 `lab38_quality.md` 的主表、自检、协议核验、判定贴到这里，并写 2–4 条讲评。）

## 8 「做完了」的判定标准

- [ ] 训练 3000 iter 跑满，`model_52998.pt` 存在，`env.yaml` 顶层 `seed: 1`；
- [ ] 25 次评估齐全（w040 × 10 + w000/w100/held-out × 5）；
- [ ] `scripts/lab38_report.py` 协议核验全 True（seed、terminations、rewards、packed 三件 sha）；
- [ ] `lab38_quality.md|json|png` 已生成，判定 (A)/(B)/(C)/(X) 有明确理由；
- [ ] run `README.md` 第 4/5 节填好；
- [ ] 结果贴回对话，等我判分 / 出 D / 同步文档 / push。
