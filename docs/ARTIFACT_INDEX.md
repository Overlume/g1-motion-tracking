# ARTIFACT_INDEX

| 路径 | 内容 | 来源/版本 | 大小 | 备注 |
|---|---|---|---|---|
| `repos/mjlab_research/` | mjlab v1.6.0 源码 | github.com/mujocolab/mjlab | ~95MB | 只读，不改其约定 |
| `repos/supermimic/` | SuperMimic 源码 | HybridRobotics/supermimic @abc124c1 | ~1.3MB | 无数据/检查点/配置 |
| `scratch/supermimic.pdf` | 论文 PDF | arXiv 2610.28480v2 | 3.5MB | 未提取正文 |
| `scratch/demo_motion.npz` | mjlab demo 动作（旧格式） | GCS mjlab_beta | 11.8MB | fps=50，6574 帧，29 关节，30 body |
| `environment/.venv/` | 项目内 Python 3.13 环境 | uv | 待测 | 见 `scripts/setup_env.sh` |

## 运行记录

- runs/20261111-001-smoke/README.md — G1 tracking 环境 GPU 冒烟（8/64/512 envs，显存与耗时）；日志 environment/logs/smoke_*env*.log。

## 脚本

- scripts/setup_env.sh — 项目内 uv + venv 安装。
- scripts/convert_demo_motion.py — GCS 旧格式 npz → v1.6.0 MotionLoader 格式。
- scripts/smoke_env.py — 最小 GPU 冒烟（NUM_ENVS/STEPS/MOTION 环境变量）。
- scripts/smoke_mem.sh — 带 nvidia-smi 采样的冒烟封装。

- runs/20261111-002-replay/README.md — 官方预训练 checkpoint 回放 + 视频；产物 outputs/videos/model_49999/（mp4/gif/frames）；日志 environment/logs/replay_demo.log。
- scripts/replay_policy.py — 加载官方 checkpoint 回放并录 mp4（无 viewer）。
- scripts/extract_frames.sh — 从 mp4 按时间抽帧，用于人工核对。
- runs/20261112-001-eval/README.md — 量化跟踪评估（MPKPE/R-MPKPE/关节误差/跌倒/倾角/脚滑），metrics.csv + summary.json。

## 2026-11-12

- runs/20261112-001-eval/ — 官方预训练策略 seed=0 量化评估（metrics.csv、summary.json、repro/summary.json、README）
- runs/20261112-002-train-smoke/ — 训练模式冒烟（512 envs，10 iter，model_0.pt / model_9.pt）
- runs/20261112-003-train-scale/ — num_envs 512/1024/4096 的耗时与显存扫描
- scripts/eval_tracking.py — 跟踪评估（MPKPE、R-MPKPE、关节 RMSE、跌倒、倾角、脚滑）
- scripts/smoke_train.sh — 训练冒烟 + nvidia-smi 显存采样
- scripts/eval_repro.sh — 同种子两次评估并对比
- outputs/videos/model_49999/960x540/ — 960x540 回放视频、gif、抽帧
- environment/logs/replay_960x540.log、eval_tracking.log、eval_tracking_repro.log、train_smoke_512env.log、train_scale_1024env.log、train_scale_4096env.log
- docs/learning/LAB01-first-run.md — 用户手做的第一个实验（回放、显存采样、改参数、读代码）

## 2026-11-13 阶段 2

- scripts/gmr_bvh_to_csv.py —— LAFAN1 BVH -> G1 pkl/csv（GMR，支持 --start-frame/--max-frames）
- scripts/csv_to_npz_local.py —— CSV -> mjlab npz（复用 mjlab MotionLoader，本地保存，不传 W&B）
- data/raw/lafan1/ —— LAFAN1 zip + 解压的 77 个 bvh（CC BY-NC-ND 4.0，勿公开再分发）
- data/processed/gmr/ —— 重定向中间产物（pkl/csv）
- data/processed/fight1_s2_134s_20s.npz —— fight1_subject2 的 134.6-154.6 s 片段（600 帧 30fps -> 999 帧 50fps）
- runs/20261113-001-retarget/ —— 本次重定向与回放的实验记录
- docs/learning/LAB02-retarget-own-clip.md —— 用户手做：fight1_subject3 重定向 + 转换 + 评估
- runs/20261113-002-eval-fight/README.md —— fight 片段量化评估（与 dance 对照表）


## 2026-11-13 16:20 新增（诊断与修复）

- scripts/replay_policy.py —— 重写：1 env 默认、逐帧 RESET 日志、episode_log.json、--ignore-terminations
- scripts/eval_tracking.py —— 重写 v2：分段统计、reset 记录、motion_frame_furthest、drift_rate_cm_s
- runs/20261113-004-eval-s3-v2/ —— S3（termination 开）：3 次 reset、completion 0.5295
- runs/20261113-005-eval-s3-cont/ —— S3（关 termination）：13.92 s 摔倒
- runs/20261113-006-eval-s2-v2/ —— S2（termination 开）：每 12.5 步 reset 一次（0.24 s 循环）
- runs/20261113-007-eval-dance1-v2/ —— dance1（v2 协议）：completion 0.9998、root_err 9.78 cm
- runs/20261113-008-continuous-render/ —— 修复后的连续录像（S2/S3，0 reset）
- runs/20261113-009-eval-s2-cont/ —— S2（关 termination）：4.28 s 摔倒、root_err 末值 289.7 cm
- outputs/videos/model_49999/960x540/fight_s2_cont/、fight_s3_cont/ —— 连续录像 + contact_2fps.png + episode_log.json
- docs/learning/LAB03-verify-no-reset.md —— 用户手做：验证 reset 已记录、录像不再重复


## 2026-11-14 新增（LAB03 复盘与可复现性）

- scripts/motion_stats.py —— npz 运动学统计（路径长度、净位移、平均/最大速度、x/y 范围、逐秒分解）
- docs/learning/LAB03-verify-no-reset.md —— 已补“我的记录”：用户 6 问作答 + 批改 + 新发现
- runs/20261113-010/011-eval-s3-repro/ —— 同 seed=0、DR 开，跑两次：fall None / 781
- runs/20261113-012/013-eval-s3-nodr/ —— 关 DR，跑两次：fall 424 / 380
- runs/20261113-014/015-eval-dance1-nodr/ —— dance1 1500 步 ×2：root_err 7.730 / 7.693（差 0.5%）
- outputs/videos/model_49999/640x360/lab3_fourenv/frame0.png —— 4 env 场景下开头只有 3 台入镜（相机取景）

## 2026-11-14（取景修复 + S3 种子分布）

- scripts/camera_fit.py：env 网格布局复现 + 自适应自由相机（v2 公式）
- scripts/replay_policy.py：新增 --camera(follow/fit/auto)、--camera-margin、--camera-elevation、--camera-azimuth、--camera-min-distance；默认 follow
- outputs/videos/model_49999/960x540/cam_default_dance1/：follow 相机 + 4 env 取景验证（dance1，400 步，frames/t0.2,t4.0.png + episode_log.json）
- outputs/videos/model_49999/960x540/cam_follow_final/：S3 摔倒场景下的取景限制证据（靠近相机的一台会被下缘切掉）
- runs/20261114-001-s3-seed101 … 005-s3-seed105：S3 五种子摔倒分布（各含 summary.json）
- runs/20261114-001-s3-seed101/README.md：五种子汇总表与命令
- docs/COMPLETION_CRITERIA.md：项目结束边界
- docs/GITHUB_UPLOAD_PLAN.md：GitHub 上传清单与提交计划
- environment/requirements.txt：uv pip freeze（142 行）

## 2026-11-14 15:20 交接（历史）

- `docs/handoffs/HANDOFF.md`（仅本地，`.gitignore` 已排除，不随仓库分发）— **唯一**交接文档；2026-11-20 把 `20261114-1520` / `20261118-2055` / `20261119-1500` / `20261120-1120` 四份旧交接合并成这一份并删除旧文件（D29）
- outputs/videos/model_49999/960x540/cam_default_dance1/：相机定稿证据（follow，4 env）

## 2026-11-17

- runs/20261117-001-m4-w15-finetune/ — M4 规模训练（4096 env × 3000 iter，weight 1.5，model_52998.pt，真实墙钟 6412 s）
- runs/20261117-002-m4-eval/ — 300 iter vs 3000 iter 评估（5 种子，comparison.md/sweep.png）
- runs/20261117-003-generalization-probe/ — 泛化探针（n=1：held-out S3 窗口 0.101、未见 S2 0.024、官方对照 0.016）
- data/processed/fight1_s3_120s_20s.npz — S3 片段 120–140 s 的 held-out 窗口（999 帧 @50 fps，sha256 4aac9984…），由 `data/raw/lafan1/bvh/fight1_subject3.bvh --start-frame 3600 --max-frames 600` 经冻结流水线生成；中间产物 `data/processed/gmr/fight1_s3_120s_20s.pkl|.csv`。LAFAN1 CC BY-NC-ND，**不公开分发**。
- runs/20261117-004-lab09-generalization/ — 泛化探针正式版（6 组合 × 5 种子，generalization.md/json）
- runs/20261117-005-m5-perturb/ — M5 受控扰动（12 格 × 5 种子，m5.md/json/png）
- configs/perturb_protocol_v1.json — M5 扰动协议 v1
- outputs/figures/{m5_perturbation,weight_sweep_lab07,m4_scale_300_vs_3000}.png + evidence/ — 报告用图与证据
- docs/REPORT.md — 项目报告 v1.0
- LICENSE — 纯 MIT；THIRD_PARTY_NOTICES.md — 第三方组件与数据许可
- runs/20261118-001-m5-threshold-refine/ — M5 阈值细化（+y × 4 档 × 5 种子，m5.md/json、README.md）
- scripts/m5_combined_plot.py — 合并多 run 的扰动结果出图
- runs/20261118-002-m5-video-check/ — M5 终止格视频核对（4 例，含复现一致性表与结论）
- outputs/figures/evidence/m5_fall_check_*.jpg — 跪坐倒地（3 例）与存活对照（1 例）的抽帧拼图
- runs/20261118-003-posture-audit/ — 零 GPU 姿态审计：80 次 rollout 三分法（39/10/31）、posture_audit.csv 逐次明细
- scripts/m5_posture_audit.py — 姿态审计脚本（复位前 0.4 s 判据 + 4 例视频自检）
- docs/learning/LAB11-posture-audit.md — LAB11 讲义（终止 ≠ 倒地，零 GPU 统计）
- scripts/lab12_recovery.sh — LAB12 恢复实验（run/report/show；6 格 × 5 种子，--ignore-terminations，推后 3 s）
- scripts/lab12_recovery_report.py — LAB12 判分器（stable / transient / down，输出 recovery.md/json）
- docs/learning/LAB12-recovery.md — LAB12 讲义（缺口、判据、四道预测题、读数顺序、坑表）
- runs/20261119-001-lab12-recovery/ — LAB12 恢复实验（6 格 × 5 种子，termination 关，推后 3 s；2 稳 / 5 恢复 / 23 倒地）
- scripts/lab12_plot.py — LAB12 分类堆叠图（outputs/figures/lab12_recovery.png）
- outputs/figures/lab12_recovery.png — 报告用图：每格 5 种子的结局构成
- docs/learning/LAB12-prediction.md — 用户四题 + 实测答案 + 判分（0.5/5）与错误模式
- scripts/lab13_mid_impulse.sh — LAB13 薄封装（LAB12 评估+判分，tag lab13-mid-impulse，格 nx_j40/nx_j45/ny_j40/ny_j45）
- docs/learning/LAB13-mid-impulse.md — LAB13 讲义（为什么选 400/450、5 道预测题、读数顺序、坑表）
- runs/20261119-002-lab13-mid-impulse/ — LAB13 冲量中点扫描（−x/−y × 400/450 N·s × 5 种子；证明非单调，D23）
- docs/learning/LAB13-prediction.md — 用户五题 + 判分（1.5/5）与“默认单调”错误模式
- docs/handoffs/HANDOFF.md — 交接（唯一文件；含 LAB16 结论与 D28，2026-11-20 合并）


## 2026-11-19（LAB14 就绪）

- docs/learning/LAB14-replication.md — LAB14 讲义（同配置重跑 3 遍测噪声底；5 道预测题、读数顺序、判读规则、通过标准）
- docs/learning/LAB14-prediction.md — LAB14 预测模板（待用户填写）
- scripts/lab14_replicate.sh — LAB14 重复实验（run/report/show；每遍写 <run>/rep<N>/，复用 LAB12 评估与判分）
- scripts/lab14_compare.py — LAB14 汇总比较（每格×每遍计数、逐种子矩阵、噪声判定、与 LAB13 基线对照）

## 2026-11-30（LAB32 2 段 / 2999 帧）

- runs/20261130-001-lab32-twoseg/：README（10 节：目的假设 / 时间线 / 协议核对 / 主探针 / 判定 / 精度审计 / 判读 / 局限 / 文件 / 下一步）、lab32_twoseg.md|json、eval/<window>/seed*/{summary.json,metrics.csv}、eval.log、arms/two/…（ckpt model_52998.pt sha fddbe5ea…32cb2d 与 packed 目录；train.log 427 MB 不入库）、git diff 快照
- scripts/lab32_twoseg.sh：build/train/eval/report/status；单臂 2 段打包，训练可中断续训，评估按 summary.json 跳过，拒绝 RUN=runs，评估前校验 iter ≥ 52998
- scripts/lab32_report.py：主探针 6 行对照表 + 自检门 + (T)/(S)/(M)/(X) 判定 + 精度/同视界 + 双面板图
- outputs/figures/lab32_twoseg.png：主探针柱状 + 「完成度 vs MPKPE」散点
- 讲义 docs/learning/LAB32-twoseg.md、预测 docs/learning/LAB32-prediction.md（未作答，只给参考回答）
- 结论：2 段 2999 帧 0.302 vs 3 段 2999 帧 0.999 → 阈值是「至少 3 段」不是总帧数；数据侧关门。D48。
## 2026-11-30（LAB31 near vs far）

- runs/20261129-002-lab31-nearfar/：README（10 节：设计 / 时间 / 协议核对 / 主探针 / 判定 / 精度审计 / 判读 / 局限 / 文件 / 下一步）、lab31_nearfar.md|json、lab31_audit.md|json、eval/<arm>/<window>/seed*/{summary.json,metrics.csv}、eval.log、arms/<arm>/…（ckpt 与 packed 目录；train.log 不入库）
- scripts/lab31_nearfar.sh：build/train/eval/report/status；两臂各 3 段打包，训练可中断续训，评估按 summary.json 跳过，拒绝 RUN=runs，评估前校验 iter ≥ 52998
- scripts/lab31_report.py：主探针 5 行对照表 + 自检门 + (N)/(F)/(X)/(M) 判定 + 精度列 + 双面板图
- scripts/lab31_audit.py：同视界审计（截到 done 帧；held-out 按种子配对 K_s）
- outputs/figures/lab31_nearfar.png：主探针柱状 + 「完成度 vs MPKPE」散点
- 讲义 docs/learning/LAB31-nearfar.md、预测 docs/learning/LAB31-prediction.md（未作答，只给参考回答）
- 结论：3 段（≈3000 帧）就够、邻接无关（near/far Δ = 0.000）；2 → 3 段是阈值；w040 MPKPE 19–21 cm 仍是自检窗的 2–3 倍。D47。

## 2026-11-29（LAB30 留两窗训练）

- [runs/20261129-001-lab30-loo](../runs/20261129-001-lab30-loo/README.md) — 5 段（fight1 S3 0–20 s + dance1 0/20/60/100 s，丢掉 40–60 / 80–100）联合训练；训练 1 h 32 min 17 s、评估 90 次 55 min 28 s；ckpt sha 4a37cec3…f15c644fcd。主表 `lab30_loo.md|json`、同视界分析 `lab30_audit.md|json`；图 `outputs/figures/lab30_loo.png`。
- 结论：留出窗完成度 **0.999 / 0.999**（10/10，Δ +0.884 / +0.690），但 MPKPE **20.8 / 21.1 cm** = 训练窗 2.5 倍；同视界 8.5 / 9.5 好于基线；终止判据 z-only → 完成度 ≠ 跟踪质量；机制（邻接 vs 片段数）未分离。见 REPORT §2.5.24、D46。
- 工具：`scripts/lab30_loo.sh`（build/train/eval/report/show）、`scripts/lab30_report.py`（三策略 + 判据 + 精度警示）、`scripts/lab30_audit.py`（同视界精度）。

## 2026-11-29（LAB29 全段覆盖训练）

- [runs/20261127-001-lab29-cover](../runs/20261127-001-lab29-cover/README.md) — 7 段（fight1 S3 0–20 s + dance1 六窗口，6999 帧）联合训练；训练 1 h 36 min 15 s、评估 90 次 56 min 12 s；ckpt sha 8958ecbb…ca0a53d。三策略 9 窗口表：`lab29_cover.md|json`；图 `outputs/figures/lab29_cover.png`。
- 结论：dance1 六窗口 in-sample 全 0.999；train MPKPE 5.65 → **17.75 cm**、root 3.86 → **16.49 cm**；heldout 0.097 → 0.094（无迁移）、unseen 0.025 → 0.065（10/10 但更飘）。见 REPORT §2.5.23、D45。
- 工具：`scripts/lab29_cover.sh`（build/train/eval/report/show）、`scripts/lab29_report.py`（三策略 + 精度表）。

## 2026-11-27（LAB28 窗口距离曲线）

- run：`runs/20261126-001-lab28-window-curve/`（README、`lab28_curve.md|json`、`lab28_audit.md|json`、`eval.log`；eval/ 下 120 个 seed 目录不入库）
- 脚本：`scripts/lab28_window_curve.sh`（build/run/report/show）、`scripts/lab28_report.py`（完成度/存活两张表 + 逐种子配对 + 形状描述 + 双面板图）、`scripts/lab28_audit.py`（零 GPU：参考难度 / 内容新颖度 / 首段对齐误差 + Spearman）
- 图：`outputs/figures/lab28_window_curve.png`
- 文档：`docs/learning/LAB28-window-curve.md`、`docs/learning/LAB28-prediction.md`
- 数据（不入库，.gitignore 忽略 data/processed）：`data/processed/dance1_{000,020,040,060,080,100}s_20s_gfix.npz`（sha 前 8 位 a5961085 / 3d19b4ea / a4f0f34a / 5dbd4a04 / 6b34de8c / c17ed1fc）

## 2026-11-26（LAB27 多片段联合训练）

- runs/20261125-004-lab27-multiclip/ — README（协议核对 / 时间线 / 四窗口表 / 逐种子 / 判读 / 局限 / 复现）+ eval_summary.md|json + motion_packed/（motion_ends [999 1999]）+ logs/（model_50000…52998.pt，ckpt sha 8745f96e…125dac）
- scripts/lab27_ground_fix.py — 参考动作地面高度校正（接触帧钳制 + 腾空帧线性插值，D41 闸门自检）
- scripts/lab27_multiclip_train.py — 多片段打包 + 训练（packed 目录绕开 mjlab 单路径校验，可中断续训）
- scripts/lab27_eval.sh、scripts/lab27_report.py — 4 窗口 × 10 种子 × 2 策略评估与出表
- data/processed/dance1_000s_20s_gfix.npz、dance1_060s_20s_gfix.npz — 校正后片段（不入库，sha 见 run README）
- docs/learning/LAB27-multiclip.md、LAB27-prediction.md — 讲义与参考回答
- outputs/figures/lab27_multiclip.png — 完成度 + 存活帧双面板图

## 2026-11-25（LAB21 世界系根位姿观测）

- 目的：P7——actor 末尾追加 `root_pos_w` / `root_vel_w` 共 6 维（160 → 166），其余全同 M4，检验「相对位姿观测有盲点」。
- 结果：**C（假设被否）**——held-out **0.100 → 0.018**、存活 1.98 s → **0.34 s**（`ee_body_pos` 终止 61 次、非摔倒）；unseen 0.025 → 0.038 但误差变差；train 0.999 不变。
- 机制：位置 3 维权重范数 0.120 / 0.124 / 0.220 vs 老维度中位 1.677（排全 166 维最后三名）、速度 1.139 / 0.917 / 1.474 → 只用速度、丢弃绝对位置；新维度归一化 std 4.50（数据 0.31 / 0.58），count 继承 5.21e9。
- run：runs/20261125-003-lab21-world-obs（README 132 行 + `eval/obs` 30 个 seed + `lab21_obs.md|json`；训练 1 h 44 + 评估 18.8 min）。
- 工具：`scripts/obs_world.py`（观测项）、`scripts/lab21_obs_train.py`（ckpt 160 → 166 扩维 + 续训）、`scripts/lab21_eval.sh`、`scripts/lab21_report.py`；`scripts/eval_tracking.py` 的 `--obs-world-root` 开关。
- 图：`outputs/figures/lab21_obs.png`。
- 决策：`docs/DECISIONS.md` D42（跨策略比误差必须先对齐存活时长；扩维热启动必须预热归一化统计；绝对位姿方向须多片段 + 规范化坐标 + 单因素）。

## 2026-11-25（LAB22 脚底接触 / 穿地校验）

- 目的：给 M2 补物理可行性证据——参考动作脚底穿地深度、接触比例、悬空时长；Part B 看策略骨盆是否比参考高。
- 结果：**4 段里 3 段 FAIL**——s3_000s（训练）穿地 max **59.6 mm**、p99 38.6 mm、接触 **34%**、最长悬空 **3.82 s**、脚底 p50 +2.8 cm；
  s2_134s 59.0 mm、dance1 53.3 mm（接触 90%）；只有 held-out 段 s3_120s 合格（16.7 mm）。
  Part B（M4 5 种子）：骨盆比参考**低 1.70–1.76 cm**（均值 −1.62，|Δ|>2 cm 占 47–48%），同批 root_err 均值 3.79–4.12 cm。
- run：runs/20261125-002-lab22-foot-contact（README 86 行 + foot_audit.md/json + policy_offset.md/json；Part A 82 s + Part B <1 s，纯 CPU）。
- 讲义/预测：docs/learning/LAB22-foot-contact.md（§7 已填实测）、LAB22-prediction.md（判分 1.5/8）。
- 工具：scripts/lab22_foot_audit.py（4 段逐帧 FK、脚底 7 块 box 的角点最低 z、接触/腾空/悬空/判定）、scripts/lab22_policy_offset.py（metrics.csv 的 pelvis_z − ref_pelvis_z）。
- 图：outputs/figures/lab22_foot_audit.png（左：四段最低脚底曲线；右：各段最大穿地柱状 + 20/50 mm 参考线）。
- 决策：docs/DECISIONS.md D41（重定向闸门：max ≤20 mm 且 p99 ≤20 mm；引用 root 误差必须带参考质量限定）。

## 2026-11-25（LAB26 −y 50/55 N·s）

- 目的：LAB25 只给 f30（摩擦 0.2–3.0）在 −y 的两个端点（45 = 0/60、60 = 60/60），补 50/55 定位 50% 交点；零训练，复用 LAB24 f30 ckpt（sha 1119f986…455ba0）。
- 结果：ny_j50 **5/5/4**（14/60，23%，CP 13.4–36.0%；vs M4 75% p=0.00385/0.00385/0.00123）、ny_j55 **20/19/19**（58/60，97%，CP 88.5–99.6%）
  → 交点 M4 ≈44.4（自检通过）→ f30 **≈51.8 N·s（+7.4）**；非倒地 root 中位 45/50/55 = 87.2 / 110.8 / 120.8 cm，退让占比 82% → 100%；
  翻转 ny_j50 5/20（103 擦边、104/107/110/115 双稳态）、ny_j55 1/20（D40）。
- run：`runs/20261125-001-lab26-y-f30-mid`（README 9 节 + `lab26_ymid.md|json` + rep1..3 各 40 个 summary.json；63.0 min，31.5 s/次）。
- 讲义/预测：`docs/learning/LAB26-y-f30-mid.md`（§7 已填实测）、`LAB26-prediction.md`（本次未作答，直接给参考回答 + 实测对照）。
- 工具：`scripts/lab26_ymid.sh`（run/report/status/show，断点续跑，启动校验 ckpt sha）、`scripts/lab26_report.py`（曲线 + 交点插值 + 三型 + 逐遍 Fisher）。
- 图：`outputs/figures/lab26_ymid.png`（左：−y 倒地率曲线 M4 vs f30；右：非倒地 root 误差）。
- 决策：`docs/DECISIONS.md` D40。

## 2026-11-25（LAB25 摩擦上界收敛）

- 目的：判定 LAB24 的「非单调 65%」与「f30 = 0/60」是否只是单训练 seed 的结果；并用 f30 ckpt 零训练扩测 −y。
- 结果：f20 seed1 **5/5/4**（14/60，23%，CP 13.4–36.0%，p=1.000 vs M4 三遍）、root 71.4、非倒地 46/46 全漂移 →
  65% 不复现；f30 seed1 **1/3/3**（7/60，12%，4.8–22.6%，p=0.091/0.451/0.695）、root 27.9 → 0/60 只部分复现；
  −y：ny_j60 **20/20/20**（f30 也全倒）、ny_j45 **0/0/0**（M4 34/60，p=1.45e-4/1.45e-4/4.51e-5；49/60 退让、root 87.2、
  骨盆 0.473–0.474 m 未触地）→ 「−y 无收益」「DR 只对 −x 有效」只在 60 N·s 饱和点成立（D39）。
- run：`runs/20261124-001-lab25-converge`（README + `lab25_converge.md|json` + 4 个臂的 `perturb/summary.json`）。
- 讲义/预测：`docs/learning/LAB25-converge.md`（§7 已填实测）、`LAB25-prediction.md`（判分 2.5/8 ≈ 1.6/5）。
- 工具与修正：`scripts/lab25_dr_seed.sh`、`scripts/lab25_report.py`（root 中位改为三遍池化、图改池化倒地率）。
- 图：`outputs/figures/lab25_converge.png`（左：nx_j60 跨 seed 池化；右：f30 的 −y 扩测）。
- 决策：`docs/DECISIONS.md` D39（另见 D35 补注、D38 决定 3/6 的完成标注）。

## 2026-11-24（LAB24 摩擦档扫描）

- `runs/20261123-001-lab24-fric-scan/` — 三臂（f14 复用 LAB23 fric / f20 0.2–2.0 / f30 0.2–3.0）× nx_j60 20 种子 × 3 遍 = 180 次评估；README + `lab24_scan.md`（三数表、三型、Fisher p）+ `lab24_scan.json`；162 MB。
- `outputs/figures/lab24_fric_scan.png` — 倒地率 / 非倒地 root 中位 / root-vs-偏离散点（三面板）。
- `scripts/lab24_fric_scan.sh`（run/train/eval/report/status，断点续训）、`scripts/lab24_report.py`（三臂三数 + 基线对比 + 图）。
- 结论：摩擦上界非单调（8% → 65% → 0%）；f30 同时满足 D37 判据（k 0/60、root 中位 18.7）但仍 21/60 漂 ≥30 cm。REPORT §2.5.16、D38。

## 2026-11-23（LAB23 DR 单档消融）

- runs/20261122-003-lab23-dr-ablation/ — 三臂（fric/com/bias）× nx_j60 20 种子 × 3 遍 + ny_j60 × 1 遍 + held-out 10 种子；
  lab23_ablation.md/json（三数表 + Fisher + 逐种子配对）、arm.log、train.log（0.9 GB/臂，不入库）
- outputs/figures/lab23_dr_ablation.png — 倒地率 / 非倒地 root 误差 / held-out 三面板
- scripts/lab23_ablate.sh — run/report/show；每臂训练 + 扰动 + held-out，幂等可续跑
- scripts/lab23_report.py — 三数口径汇总（k、root 中位、擦边/漂移/退让计数）+ Fisher 逐遍 p + 基线对照（M4/LAB20）
- docs/DECISIONS.md — D37（逐档报三数；held-out 崩塌与档位无关；三型扩展）；D36 补注
- docs/REPORT.md — §2.5.15 + §3 第 11 条 + §4 第 4/9/10 条改写 + 第 11 条新增
- docs/learning/LAB23-dr-ablation.md、docs/learning/LAB23-prediction.md（判分 1.5/8 ≈ 0.9/5）

## 2026-11-22（A1 判定口径审计）

- runs/20261122-002-transient-audit/ — 回算 LAB16/17/19/19b/20b 的 recovery.json：audit.md/json（每格 k、transient 偏离/root 中位、退让型/擦边型计数）+ README（方法、阈值理由、结论、局限、复现）
- outputs/figures/lab_transient_audit.png — 非倒地 rollout 的散点（x = 最长连续偏离 s，y = 末尾 root 误差 cm，虚线 = 退让判据 0.5 s / 30 cm）
- scripts/lab_transient_audit.py、scripts/lab_transient_audit_plot.py — 派生指标审计 + 配图；REGISTRY 里登记了 5 个 run 与 10 个格
- docs/DECISIONS.md — D36（transient 分两型；报鲁棒性必须三数齐全）
- docs/REPORT.md — §2.5.14 + §2.5.10/§2.5.13 补注 + §3 第 10 条 + §4 第 4 条改写 / 第 10 条扩写

## 2026-11-22（LAB20b 抗推对比结果）

- runs/20261122-001-lab20b-perturb/ — LAB20 权重 × LAB12 协议：2 格 × 20 种子 × 3 遍 = 120 次，**1 h 13 min 31 s**；
  -x 三遍 k = 0/0/0（p=0.0202，6 个失败种子配对转为站住）、-y = 20/19/20（p=1，seed102 系统性变差）；机制见 D35（README + fliprate.md/json + vs_m4.md + rep<N>/）
- outputs/figures/lab20b_robust.png — 逐种子 × 逐遍判定热图（nx_j60 全 transient、ny_j60 全 down 只剩 seed116 一格）
- scripts/lab20b_perturb.sh、scripts/lab20b_compare.py — 三遍 + 判分 + 翻转 + 图；Fisher + 逐种子配对对比；scripts/lab16_report.py 新增 `--intro`
- docs/DECISIONS.md — D35（DR 收益 = 退让式不倒地；鲁棒性拆成失败率 + 扰动后误差）；D34 补注
- docs/REPORT.md — §2.5.13 + §3 第 9 条 + §4 第 9/10 条 + §7 第 1 条
- docs/learning/LAB20b-robust.md（讲义 §7 实测）、docs/learning/LAB20b-prediction.md（判分 2.5/8 ≈ 1.6/5）

## 2026-11-22（LAB20 训练期 DR 结果）

- runs/20261121-003-lab20-dr/ — 训练期 DR 加强（摩擦 0.2–1.4 / 质心 ±4,±6,±6 cm / 编码器 ±0.02 rad，其余同 M4）+ 三窗口配对评估；README §5 记录「ckpt 选错」事故
- runs/20261121-003-lab20-dr/eval/lab20_eval.md|json|png — M4 vs LAB20 × 3 窗口 × 10 种子（60 次）表、机读、分组柱图
- scripts/lab20_dr_train.py — 训练入口（改 cfg 后走 launch_training；--mode smoke|full、--default-dr 对照臂）
- scripts/lab20_eval.sh — 2 策略 × 3 窗口 × N 种子评估封装（dr ckpt 排除 pretrained/）
- scripts/lab20_report.py — 完成度配对表 + 图（--figure）
- docs/learning/LAB20-dr.md — LAB20 讲义（含 ckpt sha 核对与「pretrained 陷阱」FAQ）
- docs/learning/LAB20-prediction.md — 5 题 + 结果 + 判分 3/8（1.9/5）与参考回答
- docs/DECISIONS.md — D34：DR 加强负结果、held-out 降级为「窗口记忆」指标、评估必须核对 ckpt sha

## 2026-11-21（LAB19b 结果）

- `runs/20261121-002-lab19b-px100/`：+x 100 N·s（`px_j100` = 500 N × 0.2 s）× 种子 101–120 × 3 遍 = 60 次判定（37 min 23 s）；README + `run.log` + `fliprate.md/json`
- `outputs/figures/lab19b_px100.png`：单格 3 行 × 20 列判定矩阵（无 down，104/107/109/110/112/113 有 S↔T 条纹）
- `docs/REPORT.md` §2.5.11：+x 边界收窄到 100–120、stable 份额非单调、三分类翻转 6/20
- `docs/DECISIONS.md` D33：边界区间写法、不补 px_j110、新观察只作记录、down 与 S/T 两种翻转都要报
- `docs/learning/LAB19b-px100.md`（讲义 §7）、`docs/learning/LAB19b-prediction.md`（参考回答；本次未判分）
- `README.md` 结果表、`docs/STATE.md`、`docs/PLAN.md` 已同步

## 2026-11-21（LAB19 结果）

- `runs/20261121-001-lab19-symmetry/`：+x/+y 60/80 × 种子 101–120 × 3 遍 = 240 次判定（2 h 4 min）；README + `run.log` + `fliprate.md/json`
- `outputs/figures/lab19_symmetry.png`：四向 4 面板判定矩阵（三遍全同，无竖条纹）
- `docs/REPORT.md` §2.5.10：四向边界顺序 +y < −y < −x < +x
- `docs/DECISIONS.md` D32：四向排序、「80 起全倒」对 +x 作废、翻转 0/80 的对照
- `docs/learning/LAB19-symmetry.md`（讲义 §7）、`docs/learning/LAB19-prediction.md`（判分 2.2/5 + 参考回答）
- `README.md` 结果表、`docs/STATE.md`、`docs/PLAN.md` 已同步

## 2026-11-21（LAB18 结果）

- `runs/20261120-004-lab18-x70/`：−x 70 N·s × 种子 101–120 × 3 遍 = 60 次判定（三遍 14/11/10，翻转 4/20）；README + `fliprate.md/json`
- `outputs/figures/lab18_x70.png`：种子 × 遍判定矩阵（可见 102/104/112/113 的 rep1 竖条纹）
- `docs/REPORT.md` §2.5.9：−x 第二分点与交点 65–70（≈68）
- `docs/DECISIONS.md` D31：交点定位、两向差 ≈23–24、翻转单向化记入局限
- `docs/learning/LAB18-x70.md`（讲义）、`docs/learning/LAB18-prediction.md`（判分 2.5/5）
- 脚本沿用 `scripts/lab16_fliprate.sh` + `scripts/lab16_report.py`（--title / --figure-title）

## 2026-11-20（LAB18 就绪）

- docs/learning/LAB18-x70.md — LAB18 讲义（`nx_j70`，60 次 ≈32 min；为什么是 70 不是 55/65/75、三种结果的判读、分支预案）
- docs/learning/LAB18-prediction.md — LAB18 预测模板（5 题，待用户填写）

## 2026-11-20（LAB17 −y 过渡区）

- runs/20261120-003-lab17-y-transition/ — 2 格 × 20 种子 × 3 遍 = 120 次；`ny_j45` 三遍 11/11/12（58%，[32%,81%]，翻转 3/20：102/109/115）、`ny_j50` 15/15/15（75%，[51%,91%]，0/20）→ −y 的 50% 交点在 40–45 N·s（README + fliprate.md/json + rep1..3）
- outputs/figures/lab17_ythmids.png — 种子 × 遍判定矩阵（可见 `ny_j45` 的 102/109/115 竖条纹）
- docs/DECISIONS.md — D30：−y 50% 交点 40–45；过渡区中心翻转 3/20，把「≥3 遍」扩到过渡区全部格；40 N·s 的 0/5 必须带 5 种子上界
- docs/REPORT.md — §2.5.8 −y 过渡区；§2.5.6 结论 1、§2.5.4 更正块、§3 发现 5 补 LAB17 收窄
- docs/learning/LAB17-prediction.md — 判分 2.2/5
- docs/learning/LAB17-y-transition.md — 讲义（含「RUN 不能是 runs 本身」警告与 runs 根目录自检）
- scripts/lab12_recovery.sh、scripts/lab16_fliprate.sh — 加「拒绝 runs 根目录」护栏（LAB17 事故后）
- scripts/lab16_report.py — 新增 `--title` / `--figure-title`（图标题用 ASCII，避免中文字形缺失）

## 2026-11-20（LAB16 判定翻转率）

- runs/20261120-002-lab16-fliprate/ — 2 格 × 20 种子 × 3 遍 = 120 次判定（新跑 80 次，42.8 min）；`nx_j60` 翻转 4/20、`ny_j60` 1/20（README + fliprate.md/json + rep2/rep3 + run.log）
- scripts/lab16_fliprate.sh — LAB16 run/report/show（rep1 引用 LAB15；新跑 rep2/rep3，复用 LAB12 的评估与判分）
- scripts/lab16_report.py — 翻转率统计（每格×每遍、逐种子矩阵、二进制/三分类翻转 + Clopper–Pearson CI、判定规则、种子×遍矩阵图）
- docs/learning/LAB16-fliprate.md — LAB16 讲义（三档判定规则、读数顺序、通过标准、五个坑）
- docs/learning/LAB16-prediction.md — LAB16 预测模板（待用户填写）
- docs/DECISIONS.md — D28：边界格写区间 + 核心集；翻转分「判据擦边」与「rollout 双稳态」；边界格默认 ≥3 遍
- docs/REPORT.md — §2.5.7 边界判定翻转率
- outputs/figures/lab16_flipmatrix.png — 种子 × 遍判定矩阵

## 2026-11-20（LAB15 结果）

- runs/20261120-001-lab15-boundary20/ — 4 格 × 20 种子 = 80 次；60 N·s 时 −x 6/20 vs −y 19/20（p=3.9e-5）；80 档两向 20/20（README + boundary20.md/json + recovery）
- docs/DECISIONS.md — D26：两向边界不同（−y 过渡 45→60，−x 60→80）；D27：判据附近的判定会翻转，边界格 k/N 带 ±1 种子
- docs/REPORT.md — §2.5.6 新增；§2.5.4 结论 2/3 更正
- docs/learning/LAB15-prediction.md — 判分 2.0/5
- outputs/figures/m5_impulse_sweep.png — 60/80 换成 20 种子点

## 2026-11-20（LAB15 就绪 + lab13b 补跑）

- scripts/lab15_boundary20.sh — LAB15 薄封装（run/report/show；4 格 × 20 种子 = 80 次）
- scripts/lab15_report.py — LAB15 统计（k/N + Clopper–Pearson 95% CI + Fisher 精确检验 + 图）
- docs/learning/LAB15-boundary20.md — LAB15 讲义（为什么 20 种子、读数顺序、通过标准、五个坑）
- docs/learning/LAB15-prediction.md — LAB15 预测模板（待用户填写）
- runs/20261119-001-lab13b-true-mid/ — 补跑 20 次（20/20 down；原始逐次文件仅本地，1.7 MB）+ README §6 数值漂移表
- docs/DECISIONS.md — D25 补充条：倒地/翻滚类样本的单次数值不可复现，引用时报 3 遍中位数

## 2026-11-19（LAB14 可重复性）

- runs/20261119-001-lab14-replicate/ — 2 格 × 5 种子 × 3 遍 = 30 次重复评估；判定层零变化，数值层有位级抖动（README + replication.md/json + rep<N>/）
- docs/DECISIONS.md — D25：重跑噪声判定层为 0；“再跑一遍”不能替代加种子；边界写成倒地率 + N
- docs/REPORT.md — §2.5.5 可重复性节
- docs/learning/LAB14-prediction.md — 判分 3.0/5

## 2026-11-19（LAB13 更正 + LAB13b 补测）

- runs/20261119-001-lab13b-true-mid/ — LAB13b 补测：80/90 N·s（400/450 N）× −x/−y × 5 种子 = 20 次，20/20 倒（README + recovery）
- docs/DECISIONS.md — D23 追加更正 + 新增 D24：扰动一律写“冲量 N·s（力 N × 0.2 s）”；旧“非单调/凹坑”作废
- docs/REPORT.md — §2.5.4 重写（六点单调表；5/5 从 80 N·s 起，边界 60–80 N·s）；§3 发现 5 更新
- README.md — 扰动结果行改为冲量口径 + 单调结论
- docs/learning/LAB13-mid-impulse.md — 顶部更正注 + §9 补测读数
- docs/learning/LAB13-prediction.md — 按 80/90 N·s 重判 2.5/5（旧 1.5/5 作废）
- docs/learning/LAB14-*.md / scripts/lab14_*.* — 重跑格改为 −y 60 / 80 N·s


## 2026-11-30（LAB33 结果）

- runs/20261130-002-lab33-quality/ — 误差预算完成度重算（零训练、零 GPU）：README + lab33_quality.md/json（六臂 QC@15/20/25 + TTFB + 逐种子 + 自检门 + (C) 判定）
- scripts/lab33_quality.py — 多臂 QC/TTFB 计算 + 判定（读 seed*/metrics.csv；QC 分母 = 整段步数、终止后步不进分子）
- scripts/lab33_run.sh — analyze/status/show 薄封装（默认 RUN=runs/20261130-002-lab33-quality）
- scripts/lab33_figure.py — 双面板图（完成度 vs QC@20；near/far/LAB30 逐种子）
- outputs/figures/lab33_quality.png — 上述图（REPORT §2.5.27 引用）
- docs/learning/LAB33-quality.md — 讲义（定义、预注册判据、八条判定对答案、五坑、LAB34 规格、§7 实测）
- docs/learning/LAB33-prediction.md — 预测（用户未作答，5 题参考回答）
- docs/DECISIONS.md — D49：主尺改 QC@20 + TTFB@20；LAB34 = 训练期误差预算终止
- docs/REPORT.md — §2.5.27 + §3 第 23 条 + §4 第 23 条


## 2026-12-01（LAB34 结果）

- runs/20261201-001-lab34-budget/ — 训练期误差预算终止（判定 X）：README（10 节）+ lab34_quality.md/json/png（主表、逐种子、判定、双面板图）+ train.log（不入库）
- runs/20261201-001-lab34-budget/audit/ — packed / w040 的 term_audit.json/md + virtual_term.md（离线阈值×窗口屏）
- scripts/lab34_virtual_term.py — 离线虚拟终止屏（far 干净 rollout × 滑动起点，预测不同 th/win 下的 episode 砍伐中位长度）
- outputs/figures/lab34_budget.png — report 双面板图（REPORT §2.5.28 引用）
- docs/learning/LAB34-budget-term.md — 讲义 §7 实测与讲评（含 w000 vs w100 选择性存活、为什么 (X) 不进 (C)）
- docs/learning/LAB34-prediction.md — 预测 5 题参考回答（用户未作答 → 不判分）
- docs/DECISIONS.md — D50：硬终止线关门，LAB35 = 奖励侧（r = −mpkpe_cm/20）
- docs/REPORT.md — §2.5.28 + §3 第 24 条 + §4 第 24 条



## 2026-12-01（LAB35 结果）

- runs/20261201-002-lab35-reward/ — 奖励侧 MPKPE L1（判定 X）：README（10 节）+ lab35_quality.md/json/png（主表、自检、逐种子、判定）+ train.log（不入库）
- runs/20261201-002-lab35-reward/arms/reward/ — ckpt model_52998（sha 67c50f04…）、params/env.yaml（rewards.motion_mpkpe_l1 weight 1.0 / scale_cm 20.0）、params/agent.yaml、git diff 快照
- scripts/lab35_mpkpe_reward.py — 奖励项 motion_mpkpe_l1 = -mpkpe_cm/20（与 eval 同一个 compute_mpkpe）
- scripts/lab35_reward_train.py — LAB35 训练入口（数据 / 迭代 / 种子 / 热启动同 LAB31 far；smoke / 续训）
- scripts/lab35_reward.sh — build/train/eval/report/status
- scripts/lab35_report.py — 读 eval/reward 与 far 基线、核 env.yaml 奖励项、按 D50/D51 判 (A)/(B)/(C)/(X)
- scripts/lab35_diag_ee.py — 逐末端 z 误差 rollout 诊断（5 种子 × 2 臂，定位 right_wrist_yaw_link）
- outputs/figures/lab35_reward.png — report 双面板图（REPORT §2.5.29 引用）
- docs/learning/LAB35-mpkpe-reward.md — 讲义 §7 实测与讲评
- docs/learning/LAB35-prediction.md — 预测 5 题参考回答（用户未作答 → 不判分）
- docs/DECISIONS.md — D51：mean vs max 错配，LAB36 = 逐末端 z 最大惩罚
- docs/REPORT.md — §2.5.29 + §3 第 25 条 + §4 第 25 条

## 2026-12-02（LAB36 结果）

- runs/20261201-003-lab36-eez/ — 奖励对齐终止（判定 C）：README（10 节）+ lab36_quality.md|json|png
- runs/20261201-003-lab36-eez/arms/eez/ — ckpt model_52998（sha c9db502c…）、params/env.yaml（含 motion_mpkpe_l1 + motion_ee_z_l1）、motion_packed
- runs/20261201-003-lab36-eez/eval/eez/{w040,w000,w100,heldout}/ — 25 个 metrics.csv + summary.json（eval 不入库）
- scripts/lab36_ee_z_reward.py — 奖励项 motion_ee_z_l1 = -max_{4 ee}(|z_err|)/0.25（与 ee_body_pos 同式子）
- scripts/lab36_reward_train.py — LAB36 训练入口（同时挂 mpkpe 与 ee-z）
- scripts/lab36_reward.sh — build/train/eval/report/status（ARM=eez）
- scripts/lab36_report.py — 三臂对照 + 两个奖励项核验 + 判据 (A)/(B)/(C)/(X)
- scripts/lab36_diag_zspike.py — 关掉 ee 终止跑 8 s，记录 4 末端 |z| 尖峰（far / reward / eez × 3 种子）
- outputs/figures/lab36_eez.png — report 双面板图（REPORT §2.5.30 引用）
- docs/learning/LAB36-eez-reward.md — 讲义 §7 实测与讲评
- docs/learning/LAB36-prediction.md — 预测 5 题参考回答（用户未作答 → 不判分）
- docs/DECISIONS.md — D52：时间平均 vs 瞬时最大，LAB37 = ee-z 权重定标 4.0

## 2026-12-02（LAB37 结果）

- runs/20261202-002-lab37-eez4/ — ee-z 权重 4.0（判定 X）：README（10 节）+ lab37_quality.md|json|png
- runs/20261202-002-lab37-eez4/arms/eez4/ — ckpt model_52998（sha 707de7c5…）、params/env.yaml（motion_ee_z_l1 weight 4.0）、motion_packed
- runs/20261202-002-lab37-eez4/eval/eez4/{w040,w000,w100,heldout}/ — 25 个 metrics.csv + summary.json（eval 不入库）
- scripts/lab37_reward.sh — build/train/eval/report/status（ARM=eez4，EEZ_WEIGHT=4.0）
- scripts/lab37_report.py — 四臂对照（far / reward / eez / eez4）+ 两个奖励项核验 + (A)/(B)/(C)/(X)
- outputs/figures/lab37_eez4.png — report 双面板图（REPORT §2.5.31 引用）
- docs/learning/LAB37-eez4-reward.md — 讲义 §7 实测与讲评
- docs/learning/LAB37-prediction.md — 预测 5 题参考回答（用户未作答 → 不判分）
- docs/DECISIONS.md — D53：奖励侧精度路线关门，far 锁定交付基线，LAB38 = far 第二训练 seed

## 2026-12-02（LAB38 结果）

- runs/20261202-003-lab38-far-s1/ — far 第二训练 seed（判定 X）：README（10 节）+ lab38_quality.md|json|png
- runs/20261202-003-lab38-far-s1/arms/far_s1/ — ckpt model_52998（sha 41c6858d…）、params/env.yaml（seed: 1）、motion_packed
- runs/20261202-003-lab38-far-s1/eval/far_s1/{w040,w000,w100,heldout}/ — 25 个 metrics.csv + summary.json（eval 不入库）
- scripts/lab38_seed.sh — build/train/eval/report/status（ARM=far_s1、--seed 1）
- scripts/lab38_report.py — far vs far_s1 逐种子配对 + 协议核验 + (A)/(B)/(C)/(X)
- outputs/figures/lab38_seed.png — report 双面板图（REPORT §2.5.32 引用）
- docs/learning/LAB38-seed.md — 讲义 §7 实测与讲评
- docs/learning/LAB38-prediction.md — 预测 5 题参考回答（用户未作答 → 不判分）
- docs/DECISIONS.md — D54：交付基线按两 seed 报、不再加 seed、转交付收尾

## 2026-12-02（交付收尾）

- README.md — 结果表补齐 LAB29–LAB38 十行（原被误插到「取景参数」之后）；加「口径（2026-12-02）」与「far 两个训练 seed」blockquote；快速开始第 4 步改成协议口径（--max-steps 0）。
- docs/REPORT.md — §0 新增「交付状态（2026-12-02，D54）」段；§3/§4 第 23 条加单训练 seed 限定；§5 复现命令写实（去 `<ckpt>`/`<bvh>` 占位符、修正 csv_to_npz 参数、加 LAB31 far 与协议口径评估）；§6 加「产物不入库」说明。
- docs/PLAN.md — 新增「交付收尾」项。
- docs/DECISIONS.md — D54（LAB38 结果时写入，交付按两 seed 报）。

## 2026-12-02（LAB39 工具与讲义）

- scripts/lab27_multiclip_train.py — 新增 `--root-weight`（默认 None；参数 :92-93、覆盖 :155-157 的 `motion_global_root_pos.weight`）
- scripts/lab39_protocol.sh — far15 协议回归 build/train/eval/report/status
- scripts/lab39_report.py — far s0 / far s1 / far15 三臂 + 协议核验 + (A)/(B)/(C)/(X)
- docs/learning/LAB39-root-weight.md — 讲义（漂移证据、设计、判据、命令、FAQ、完成判定）
- docs/learning/LAB39-prediction.md — 预测 5 题（参考回答待结果后写）
- docs/DECISIONS.md — D55：协议漂移与 LAB39 判据

## 2026-12-02（LAB39 结果）

- runs/20261202-004-lab39-root-w15/README.md — 10 节（主表、逐种子悬崖、训练窗/held-out、训练统计、判定、读法、限制）
- runs/20261202-004-lab39-root-w15/lab39_quality.md|json — 三臂判分表与原始数据（协议核验 PASS）
- outputs/figures/lab39_root_w15.png — 三柱 + 逐种子 QC@20 双面板图（REPORT §2.5.33 引用）
- docs/REPORT.md — §2.5.33 + §3 第 29 条 + §4 第 29 条
- docs/DECISIONS.md — D56：1.5 不采纳、交付保持 0.5 两 seed、不再开权重实验
- docs/learning/LAB39-root-weight.md — 讲义 §7 实测与讲评、预测参考回答（用户未作答 → 不判分）

## 2026-12-03（v1.0 结项）

- README.md — 标题下新增「结项状态（v1.0）」：交付基线两 seed、冻结协议、扰动边界、已知限制。
- docs/REPORT.md — 版本行标注 tag `v1.0.0`；§0 新增 §0.1「结项口径」；§7 未来工作重排（扰动闭环、覆盖率问题已答、新增终止线标定与统计加固）。
- docs/PLAN.md — 历史未勾条目逐条标注（M2 校验项、M4/M5/M6 验收、M3 训练清单 5 条、取景复验）；末尾新增「结项（v1.0）」。
- docs/DECISIONS.md — D57：v1.0 结项、冻结清单、已关闭方向、未来工作三项。
- docs/STATE.md — 头部「当前阶段」加结项；末尾新增「项目结项（v1.0）」小节。
