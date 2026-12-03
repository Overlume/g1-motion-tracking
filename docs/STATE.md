# STATE

最后更新：2026-12-03 (+08:00)
当前阶段：**v1.0 已结项（2026-12-03，D57，tag `v1.0.0`），默认暂停，不再重跑 LAB12–LAB39；冻结协议与交付数字见 README 顶部与 REPORT §0.1**。M0–M6 全部完成并已公开；**LAB39 协议回归已完成（2026-12-02，D56，判定 (X)）**：把 `motion_global_root_pos.weight` 恢复成 M4 的 **1.5** 后，训练窗 w100 QC@20 0.844 → **0.948**、MPKPE 11.6 → **7.0**，但 w040 **7/10** 种子在 **6.0 s** 被 `ee_body_pos`（腕 z）终止（far 0/10）→ 完成度 **0.627**、QC@20 **0.311**、预注册门不过 → **1.5 不采纳**，交付保持 far 的 0.5 两 seed；奖励/协议侧不再开权重实验。**LAB38 far 第二训练 seed 已完成（2026-12-02，D54，判定 (X)）**：同协议只换 agent seed 0 → 1，w040 完成度 **0.800**（6/10 种子 0.999、4/10 在 **6.0 s** 被 `ee_body_pos` 腕 z 终止）、QC@20 **0.454**（Δ −0.037，6/10 为正）→ **完成度 0.999 不可复现、呈双峰**；交付按两 seed 报（0.999/0.491 vs 0.800/0.454），不再加 seed，转交付收尾。**LAB37 权重定标已完成（2026-12-02，D53，判定 (X)）**：`motion_ee_z_l1` 权重 1.0 → 4.0 后自检门崩（w100 0.108 / 0.037，1–2 s 被 left_wrist_yaw 顶线），训练 episode 287–322 → **143–159 步**、Mean reward 11.7–13.5 → **4.65–5.31** → **奖励侧精度路线关门，far（0.999 / 0.491）锁定交付基线**；下一枪 LAB38 = far 第二训练 seed。**LAB36 奖励对齐终止已完成（2026-12-02，D52，判定 (C)）**：在 LAB35 奖励上加 `−max_{4 ee}(|z_err|)/0.25`（w 1.0）后，8 s 不终止诊断显示均值 max|z| 0.107–0.130 → **0.090–0.098**、首次越界 4.62 → **5.96 s**，w040 完成度 0.263 → **0.300**、QC@20 0.170 → **0.184**；但越界仍是 1–2 帧尖峰（0.33–0.39 m）且恰在 episode 截断处，奖励项只占回报 ≈1% → 只买到约 1 s。**LAB35 奖励侧精度已完成（2026-12-01，D51，判定 (X)）：`r = −mpkpe_cm/20`（14 body 平均 MPKPE，weight 1.0）让 w040 首段 QC@20 从 0.492 抬到 0.687（+0.195，10/10）、MPKPE 20.9 → 15.6、root 20.2 → 12.9，但每条 rollout 在 4.7–5.4 s 被 `ee_body_pos` 终止（右腕 z 0.243–0.260 m，far 同窗口 0.146–0.165 m）→ 完成度 0.999 → 0.263、整段 QC@20 0.170；两个训练窗自检通过（w100 QC@20 0.962 > far 0.844）→ 失败是「平均 vs 最大」错配，不是学不会、也不是 starvation。下一枪 LAB36 = 再奖励里加 `motion_ee_z_l1 = −max_{4 ee}(|z_err|)/0.25`（weight 1.0）。** **LAB34 训练期误差预算终止已完成（2026-12-01，D50，判定 (X)）：把「mpkpe 或 root > 20 cm 连续 0.5 s」加成训练期终止项后，w040 QC@20 0.491 → 0.055、完成度 0.999 → 0.166（10/10 更差，配对 Δ −0.436），训练窗 w000 0.999/0.924 但 w100 0.109/0.031；机制 = 快片段上基线自己有 14.3% 步数越界，终止项把 episode 砍到 1–2 s → starvation，策略只学会「不会被砍的那一段」。硬终止线关门，下一枪 LAB35 = 奖励侧（r = −mpkpe_cm/20）。** **LAB33 误差预算完成度已完成（2026-11-30，D49）：完成度 0.999 的 3 段臂 QC@20 只有 0.589 / 0.491（10/10，判定 (C)）、TTFB@20 中位 1.7–2.2 s → 一半时间不在 20 cm 预算内；方法侧主尺改为 QC@20 + TTFB@20，下一枪 LAB34（训练期误差预算终止）。** **LAB32 2 段 / 2999 帧已完成（2026-11-30，D48）：w040 0.302（10/10，k=0），3 段同样 2999 帧是 0.999（Δ −0.697）→ 阈值是「至少 3 段」不是总帧数；自检 1.000 / 0.999、held-out 0.100，数据侧关门。** **LAB31 near vs far 已完成（2026-11-30，D47）：两臂都是 3 段、只改距离，w040 完成度都 0.999（Δ = 0.000）→ 3 段是阈值、邻接无关；但 MPKPE 19.1/20.9 cm ≈ 自检窗的 2–3 倍（仍是「不终止但不准」）。** **LAB30 留两窗训练已完成（2026-11-29，D46）：留出窗 0.999/0.999（10/10，Δ +0.884/+0.690），但 MPKPE 20.8/21.1 cm = 训练窗 2.5 倍；终止判据只看 z ±0.25 m → 完成度能外溢、精度不能；机制（邻接 vs 片段数）未分离 → LAB31。** **LAB29 全段覆盖训练已完成（2026-11-29，D45）：7 段都能背下来（in-sample 0.999），但 train MPKPE 5.65 → 17.75 cm、同动作未见窗口无迁移，覆盖率判据必须留 held-out 窗口；**扰动结论已闭环（LAB12–LAB19b）；训练期 DR 路线已闭环（LAB20 负结果 + LAB20b 抗推对比）：held-out 0.100 → 0.018、-x 60 N·s 失败率 30% → 0% 但扰动后 root 误差 18.7 → 92.9 cm、-y 无收益（D34/D35）；判定层已审计（A1，D36）：k=0 分「擦边型」与「退让型」，+x 80 N·s 属擦边（偏离 0.2 s、root 4.5 cm），DR 的 −x 60 N·s 是 60/60 全退让（偏离 0.76 s、root 93 cm）。训练期 DR 单档消融已完成（LAB23，D37）：**只有摩擦档降 −x 失败率**（28% → 10%，且 54/54 非倒地全是「漂移式」、root 中位 81 cm），质心档 72%、编码器档 95% 反而更差；三臂 held-out 同为 0.018 → 崩塌与档位无关。摩擦上界强度扫描已完成（LAB24，D38）：**非单调**——0.2–1.4 → 8%、0.2–2.0 → 65%、0.2–3.0 → 0%；只有 3.0 档同时满足 D37 判据（k 0/60、非倒地 root 中位 18.7 cm ≈ M4 的 18.2），但仍有 21/60 漂 ≥30 cm、单 seed 三遍极差 49.5 cm → 不能写「漂移解决」。摩擦上界收敛已完成（LAB25，D39）：跨训练 seed 后
**f20 的 65% 不复现**（seed1 5/5/4 = 23%，p=1.0 vs M4；但 root 68.7 → 71.4、非倒地全漂移）、**f30 的 0/60 只部分复现**
（seed1 1/3/3 = 12%，p=0.09–0.70）；但 3.0 档**确实改 −y**——45 N·s 从 57% 降到 0/60（退让型、root 87 cm），60 N·s 仍 100%
→ 「−y 无收益」只在 60 N·s 饱和点成立。**−y 过渡区已补点（LAB26，D40）**：f30 在 ny_j50 = **5/5/4（14/60，23%）**、
ny_j55 = **20/19/19（58/60，97%）** → 交点从 ≈44.4 推到 **≈51.8 N·s（+7.4）**，但 55 已 97%、60 仍 100%（天花板没动），
代价是非倒地 root 中位 87 → 111 → 121 cm、退让占比 82% → 100%，且 ny_j50 有 5/20 个种子翻转。
**M2 遗留项已闭环（LAB22，D41）**：4 段参考里 3 段穿地 >50 mm（训练段 s3_000s **59.6 mm**、p99 38.6、接触仅 **34%**、
最长双足离地 **3.82 s**，脚底中位悬空 2.8 cm），只有 held-out 段合格（16.7 mm）；策略以骨盆 **−1.62 cm** 被动补偿
→ M4 的 3.90 cm root 误差里 ≥1.6 cm 属参考不可行，完成度 0.999 只能读作「没摔、跑完」。**观测侧已试过（LAB21，D42）**：actor 追加世界系根位置/速度（160 → 166）→ held-out 0.100 → **0.018**、存活 1.98 s → **0.34 s**（`ee_body_pos` 终止 61 次、不是摔倒），位置 3 维第一层权重范数仅 0.12–0.22（老维度中位 1.68）、速度三维 0.92–1.47 → 模型只用了世界系速度 → 按当前实现判否；**数据侧扩容第一轮已完成（LAB27，D43）**：训练加第二段 dance1 0–20 s（gfix）后，dance1 的另一窗口 0.061 → **0.108**（+0.046，9/10 更好），但 held-out 0.099 → 0.097、unseen 0.025 → 0.026 持平 → 属「只涨训练动作家族」；代价是 train 的 MPKPE +33%、root 误差 +56%。下一步（LAB28）改为同动作距离曲线。
入口提示：本文件后面的小节按时间累积；**当前事实以本文件末尾最新小节 + `docs/handoffs/HANDOFF.md`（唯一交接，仅本地）为准**。；**数据侧第二轮（LAB28 窗口距离曲线）已完成**（2026-11-27，D44）：同一段动作六个 20 s 窗口上，LAB27 = 0.999 / 0.244 / 0.055 / 0.108 / 0.309 / 0.101（**非单调**）、5/6 窗口优于 M4、40–60 s 反向 −0.060，距离 vs Δ 的 ρ = −0.600（p=0.21）、内容新颖度 vs Δ 的 ρ = −0.886（p=0.019，探索性）→ **记忆没有可测的时间半径**；下一步做「全段覆盖训练」（LAB29，覆盖 vs 相似）

## 当前阶段完成标准

- 官方身份、代码开放度、数据来源、许可、硬件可行性均有可引用证据。✅
- 本地隔离环境可运行，且能用至少一种方式证明 MuJoCo Warp 在本机 GPU 上工作。✅（20261111-001-smoke）
- 路线已决定。✅（D2：mjlab 基线优先；用户授权智能体代选）

## 已验证成果（含证据）

1. **SuperMimic 身份**：arXiv 2610.28480v2，Qiayuan Liao 等，UC Berkeley，CoRL 2026；项目页 https://supermimic.github.io/；仓库 https://github.com/HybridRobotics/supermimic（Apache-2.0）。证据：docs/SOURCES.md。
2. **代码完整度**：仅 src + tests + pyproject + uv.lock；无 configs/数据/检查点/文档；默认训练 4096 envs；运动数据走 W&B registry（默认 supermimic/wandb-registry-motions/lafan_run1_subject5）。证据：repos/supermimic/README.md、repos/supermimic/src/supermimic/scripts/train.py、repos/supermimic/src/supermimic/runners/supermimic_runner.py。
3. **mjlab 基线**：mjlab v1.6.0（Apache-2.0），含 Mjlab-Tracking-Flat-Unitree-G1，G1 跟踪 14 个 body、脚底摩擦、ee_body_pos 终止条件；mjlab demo 会从 GCS 下载预训练 checkpoint 与 LAFAN dance1 动作（num_envs=8）。证据：repos/mjlab_research/src/mjlab/scripts/gcs.py、repos/mjlab_research/src/mjlab/tasks/tracking/config/g1/env_cfgs.py。
4. **动作格式**：v1.6.0 MotionLoader 需要 root_pos_w/root_quat_w(wxyz)/root_lin_vel_w/root_ang_vel_w/joint_pos/joint_vel/joint_names；GCS demo npz 是旧格式（body_pos_w 等，29 关节/30 body/6574 帧/50fps/11.8MB）。已写 scripts/convert_demo_motion.py 转换，产物 data/processed/lafan_dance1_subject1.npz（6574 帧，root_pos z 0.288-0.842）。证据：repos/mjlab_research/src/mjlab/tasks/tracking/mdp/commands.py:52-110。
5. **数据许可**：BONES-SEED 为专有许可，仅 Academic User / Qualifying Startup；HF 上 gated=auto，g1.tar.gz 23.5GB。决定不使用（D4）。
6. **硬件**：RTX 3060 Laptop 6GB（compute 8.6，驱动 616.64/CUDA 13.4）、20 核、WSL 内存 7.6GB、磁盘可用 918GB；WSL GPU 直通正常。
7. **项目内隔离环境**：scripts/setup_env.sh（uv 在 environment/bin/uv，缓存/解释器都在项目内）；Python 3.13.18 + torch 2.15.0+cu132（cuda True）+ mujoco 3.16.0 + mujoco-warp 3.16.0 + warp-lang 1.19.0，142 包，.venv 6.3GB。日志 environment/logs/setup_env.log。

## 冒烟实测（20261111-001-smoke，play 模式，warm）

| num_envs | create (s) | ms/iter | env-steps/s | nvidia-smi 峰值 |
|---|---|---|---|---|
| 8 | 7.73 | 17.76 | 450 | ~215 MiB |
| 64 | 7.87 | 19.86 | 3,223 | — |
| 512 | 8.08 | 28.83 | 17,760 | 283 MiB |

结论：6GB 显存不是障碍；每步耗时几乎与 env 数无关（固定开销主导）。首次冷启动 create 64s（kernel 编译），之后 ~8s。torch 显存统计无效（mujoco-warp 自带 mempool），须用 nvidia-smi。

## 未验证 / 未知

- **训练模式**（play=False，含 replay buffer / RSL-RL PPO 更新）的可行 num_envs、每迭代耗时、CPU 内存占用。
- WSL 7.6GB 内存是否够 512+ envs 的观测/回放缓冲。
- SuperMimic 的 W&B registry 是否公开可下载。
- LAFAN1 原始 BVH 的许可细则（若后续需要更多动作）。

## 运行中任务

- 无。

## 阻碍与失败尝试

- GitHub/HF 页面直接抓取多次超时或被 403（改用 curl + raw/API 成功）。
- supermimic 首次 git clone 报 TLS 中断，重试成功。
- 冒烟首次在 300s 预算内未打完（kernel 编译慢），非失败，需更长预算重跑。
- UNC 路径上 tools.edit 偶发 GetFileSecurityW EIO，改用 WSL 内 python 改文件。
- 后台 bash job 运行期间再发起别的 ops_bash 会触发 dsh-ops 执行树链接竞争：报 EXECUTOR_UNAVAILABLE / link awk.exe ... No command was executed；等后台 job 结束后自动恢复。教训：后台任务运行时不并发跑其他 bash 命令。

## M1 进展（20261111-002-replay）

- 官方预训练 checkpoint（model_49999.pt，6.77MB，sha256 校验通过）在 play 模式回放成功，4 envs，301 步。
- EGL 离屏渲染可用：视频 outputs/videos/model_49999/rl-video-step-0.mp4（320x240/50fps/300 帧）与 replay.gif。
- 观察：G1 在棋盘地面完成舞蹈动作（t=2.0s 展臂，t=4.0s 收臂），说明 checkpoint 加载、动作命令驱动闭环、渲染链路都通。

## M1 中间状态（数字已被下方"M1 完成"取代，仅作历史）

- 官方预训练 checkpoint（model_49999.pt）回放成功：960x540 视频 outputs/videos/model_49999/960x540/rl-video-step-0.mp4（600 步 = 12.02 s）。
- 量化评估完成（runs/20261112-001-eval）：全部 6574 步（131.48 s）跟踪，未跌倒；MPKPE 均值 7.36 cm / p95 14.12 cm；R-MPKPE 均值 3.36 cm；关节位置 RMSE 0.108 rad；pelvis 倾角误差均值 2.49°。
- 已知缺陷：eval 脚本未固定随机种子（两次运行 MPKPE 10.2 vs 7.36 cm）；脚滑指标用踝 link 位移，转身时高估。

## 下一步最小动作（M1 剩余）

1. eval 固定种子（cfg.seed），并改进脚滑指标（用足底接触点/接触传感器）。
2. 训练模式实测（play=False，512 envs 迭代耗时 / CPU 内存），为 M3 铺垫。
3. 读 SuperMimic 的 world model 代码，写一页对比笔记（M6 的素材）。

## M1 完成（2026-11-12）—— 当前事实以此为准

- 阶段 1 验收全部达成：回放、量化评估、训练模式实测。
- 官方预训练 checkpoint（scratch/model_49999.pt）在 lafan_dance1_subject1.npz（6574 帧 / 131.48 s）上跑完全程，无跌倒，track_completion=1.0。
- 指标（seed=0，runs/20261112-001-eval）：MPKPE 均值 10.738 cm（p95 17.432）、R-MPKPE 均值 3.42 cm（p95 5.58）、关节位置 RMSE 0.1084 rad、关节速度 RMSE 0.9504、 pelvis 倾角误差均值 2.564°、脚滑左 448.4 / 右 546.6 cm。
- 可复现性：同种子两次，MPKPE 10.738 vs 10.753，关节 RMSE 完全一致，脚滑差约 0.5%。早期未固定种子的 7.36/10.2 cm 作废。
- 训练模式实测：512 env 0.82 s/iter，1024 env 1.03 s（653 MiB），4096 env 1.76-1.90 s（1871 MiB）；6GB 可开官方默认 4096 envs。检查点 20MB 正常保存（runs/20261112-002/003）。
- 视频：outputs/videos/model_49999/960x540/rl-video-step-0.mp4（960x540，600 步 = 12.02 s）。

## 下一步最小动作（2026-11-13 更新）

1. **用户手做 LAB02**（docs/learning/LAB02-retarget-own-clip.md）：自己把另一个 LAFAN1 片段（fight1_subject3 前 600 帧）重定向、转 npz、跑评估，先预测再对结果。
2. 补 LAB01 的三次耗时数字（1/2/4 envs）。
3. M3：用 fight npz 做最小训练（4096 envs，几百次迭代），用户亲手改一个参数并先预测后对比 R-MPKPE。

## M2 进展（2026-11-13）—— 动作来源换成 LAFAN1 + GMR

- LAFAN1 原始数据已下载：data/raw/lafan1/lafan1.zip（144,051,503 B，sha256 ea918082...65a977），解压 77 个 bvh 到 data/raw/lafan1/bvh/（30 fps）。许可 CC BY-NC-ND 4.0，个人非商业本地可用，重定向产物不公开。
- GMR v0.2.0 已装在项目内 environment/gmr-venv（torch 2.15.0+cpu、mujoco 4.0.1），支持 bvh_lafan1 -> unitree_g1。
- 新脚本：scripts/gmr_bvh_to_csv.py（BVH -> pkl/csv，支持 --start-frame/--max-frames）、scripts/csv_to_npz_local.py（CSV -> mjlab npz，复用 mjlab MotionLoader，不传 W&B）。
- 首个自制动作：data/processed/fight1_s2_134s_20s.npz（fight1_subject2 的 134.6-154.6 s 最激烈窗口，600 帧@30fps -> 999 帧@50fps）。
- 校验：关节顺序与 mjlab G1 完全一致（order match True），关节限位越界 0 个，重定向 600 帧耗时 6.1 s（约 20 ms/帧）。
- 官方预训练策略在 fight 片段（runs/20261113-002-eval-fight，seed 0）：完成率 1.0、无跌倒，但 R-MPKPE 3.42 -> 8.18 cm、关节 RMSE 0.108 -> 0.301 rad、倾角误差 2.56 -> 7.55 度、pelvis 平均高度 0.743 -> 0.655 m。结论：平衡没崩，姿态跟踪明显退化。
  - 2026-11-13 16:20 更正：这一条作废。当时 replay/eval 脚本忽略 dones，episode 被 ee_body_pos 终止后环境自动 reset、动作从第 0 帧重播，24 步（0.48 s）就再次触发，实际评估的是 0.24 s 循环（reset 79 次、motion_frame_furthest=13、completion 0.013）。真实行为见下方 M2 更正一节：4.28 s 摔倒、root_err 末值 289.7 cm。
- 回放视频：outputs/videos/model_49999/960x540/fight1_134s/rl-video-step-0.mp4（1000 步 = 20.0 s）。

## 未验证 / 未知（2026-11-13 更新）

- GMR 重定向的物理可行性（人体 1.75 m 缩比到 G1、脚部接触假设）未单独验证，可能贡献一部分跟踪误差。
- 只有 fight1_subject2 一个片段；跨 subject（fight1_subject3/5）是否一致未测。
- 用户 LAB01 的三次耗时（1/2/4 envs）仍未回报。

## 带练模式调整（2026-11-12，用户反馈）

- 用户明确表示"全是你在操作，我好像只是在看你的结果"。后续每个单元先给用户可独立执行的 LAB（命令、预期输出、卡住处理），用户做完回报再继续；代操作只用于用户明确不做的部分。
- LAB 放 docs/learning/LABnn-*.md，用户回报结果写进 docs/learning/ 学习记录。


## M2 更正与实测诊断（2026-11-13 16:20）—— 当前事实以此为准

### 一、录像“约 3 秒有效后重复”的根因（已定位并修复）

- 旧版 scripts/replay_policy.py 的循环体只有 env.step(actions)，完全忽略 dones；旧版 scripts/eval_tracking.py 虽然把 done 写进 csv，也从不处理。
- mjlab 的 ManagerBasedRlEnv 在 termination 为真时自动 reset，并把 motion 相位清零（play 配置 sampling_mode 为 start）；录像器 video_recorder.py:131-132 又一定录满 video_length 帧才停 → 机器人回到起始姿态、参考继续推进，看起来就是动作反复从头播放。
- 4 env 同录时各 env 的 reset 时刻不同，所以画面里不同机器人各演各的（反复出现的起始张臂姿态）。
- 修复：scripts/replay_policy.py 改为 1 env 默认、逐帧打印 RESET（含 step、t、触发项、回到的 motion frame）、写 episode_log.json、新增 --ignore-terminations；scripts/eval_tracking.py v2 记录 motion_frame/done/fired、输出 reset 次数与触发项、按段统计。

### 二、修复后的实测（1 env，seed 0，官方预训练 checkpoint）

| 动作 | 帧数 | reset | completion | MPKPE cm | R-MPKPE cm | root_err cm | 关节 RMSE rad | 结果 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dance1 | 6574 | 1 | 0.9998 | 10.74 | 3.42 | 9.78 | 0.108 | ok 131.48 s |
| S3-terminations-on | 999 | 3 | 0.5295 | 95.27 | 9.73 | 94.42 | 0.236 | ok 19.98 s |
| S3-terminations-off | 999 | 0 | 0.6977 | 111.67 | 12.73 | 109.15 | 0.254 | 13.92 s fall |
| S2-terminations-off | 999 | 0 | 0.2152 | 137.56 | 27.26 | 132.16 | 0.397 | 4.28 s fall |

- S2 / S3 传 --ignore-terminations 后不再被打断，看到的就是策略真实行为：S2 在 4.28 s 摔倒，S3 在 13.92 s 摔倒。
- 参考动作自身速度（由 npz 的 root_pos_w 计算，dt=0.02）：S2 路径 34.42 m、净位移 2.45 m、平均 1.72 m/s、峰值 5.79 m/s；S3 路径 18.01 m、平均 0.90 m/s、峰值 2.56 m/s；dance1 路径 79.33 m、平均 0.60 m/s、峰值 2.15 m/s。

### 三、漂移归因（每条都有实测支撑）

1. 不是脚滑：漂移增量与脚滑的相关系数 corr = 0.066；S3 全程脚滑 187/259 cm，而根位移误差达 339 cm。
2. 不是 reset 污染：漂移从 step 0 起单调增长（0.2 -> 45.6 cm 只用 2 s）；同一个脚本测 dance1 的 root_err 只有 9.78 cm、drift_rate 0.01 cm/s。
3. 是根速度跟不上 + 没有全局位置反馈：观测里只有相对 anchor（motion_anchor_pos_b/ori_b），全局项只有奖励权重 0.5 / std 0.3（tracking_env_cfg.py:210-219），策略结构上看不到自己在世界里的位置与朝向 → 一旦落后就补不回来（S3 yaw 误差 |mean| 36.5 度、最大 ±333 度）。
4. 速度是分界线：0.60 m/s（dance1）root_err 9.78 cm；0.90 m/s（S3）段内漂移 14.31 cm/s、误差成批冲到 338.9 cm；1.72 m/s（S2，峰值 5.79）4.28 s 摔倒。

### 四、修复后的连续录像

- outputs/videos/model_49999/960x540/fight_s2_cont/rl-video-step-0.mp4（999 帧 / 19.98 s，0 reset，4.28 s 摔倒后在地上挣扎到结束）
- outputs/videos/model_49999/960x540/fight_s3_cont/rl-video-step-0.mp4（999 帧 / 19.98 s，0 reset，13.92 s 摔倒）
- 两个目录都含 episode_log.json（ignore_terminations: true、reset_count: 0）与 contact_2fps.png（4x5 抽帧总览）。

## 下一步最小动作（2026-11-13 16:20 更新）

1. 用户手做 LAB03（docs/learning/LAB03-verify-no-reset.md）：自己用修复后的脚本复测 S2/S3，先读 episode_log.json 与 segments，判断录像是否还会重复并解释原因。
2. M3 训练侧（每条都要同一套验收）：提高 motion_global_root_pos 权重 / 收紧 std；给观测补全局根位置或根速度；加水平漂移 termination；用 S3 与 dance1 复测，对比 root_err 与 R-MPKPE。


## LAB03 复盘与可复现性排查（2026-11-14 13:25）

- 用户 LAB03 作答已整理进 docs/learning/LAB03-verify-no-reset.md 的“我的记录”，共 6 问：
  - 对：连续录像判据（reset_count=0）、ee_body_pos 的四个刚体、sampling_mode=start 的解释、预测会摔倒、drift_rate 自己拟合成功。
  - 半对（已批改）：把 ignore_terminations 说成“检测到终止后不 reset 而是等录像完成” —— 实际是把 termination_manager.compute 换成恒 False；把旧 completion 1.0 归因于“不 reset” —— 实际是旧脚本忽略 dones、继续数步数（006 也 reset 了 79 次）。
  - 未完成：参考动作路径长度/速度（已补 scripts/motion_stats.py，待用户自己跑）。
- 用户的 lab3_check 日志显示 reset 在 6.68 s（step 334）与 7.90 s（step 395），与我们记录的 10.56 s 不一致 → 由此发现可复现性问题。
- 可复现性实测：dance1 1500 步两次差 0.5%（7.730 vs 7.693 cm）；S3 同 seed 两次差异很大（摔倒步 380 / 424 / 652 / 695 / 781，一次不摔）。结论见 D11。
- 脚本改动：scripts/replay_policy.py 与 scripts/eval_tracking.py 新增 --seed（默认 0）与 --keep-dr（默认关闭 base_com / encoder_bias / foot_friction 启动随机化）；episode_log 与 summary.json 记录 seed、keep_startup_dr。
- 4 env “各演各的”根因（回答用户问题）：每个 env 用自己的随机流采样上述启动随机化，再加上动作混沌，不是四个不同 seed；画面只剩 3 台是相机取景固定、640x360 有一台出画（frame0.png 开头即 3 台）。
- 新 run：runs/20261113-010/011（S3，DR 开，复现测试）、012/013（S3，DR 关）、014/015（dance1，DR 关，1500 步）。
- 当前最需要补的数字：S3 与 dance1 的多 seed 分布（N=5），用它替换 D10 里的单次摔倒时间。


## 取景修复与 S3 多 seed 分布（2026-11-14 14:10）—— 当前事实以此为准

### 一、4 env 只显示 3 台机器人：根因与修复

- 根因（读码确认，不是推测）：`repos/mjlab_research/src/mjlab/viewer/offscreen_renderer.py:186-217` 的 `_get_env_ids()` 只把 `cfg.env_idx` 和最近 `max_extra_envs` 个邻居提交给 `mjv_addGeoms`；`ViewerConfig.max_extra_envs` 默认 2（`repos/mjlab_research/src/mjlab/viewer/viewer_config.py:38`）→ 任何分辨率、任何 num_envs 下**最多只渲染 3 个 env**。第 4 台不是"出画"，是根本没进渲染列表。
- 更正：本文件 2026-11-14 13:25 段末"画面只剩 3 台是相机取景固定、640x360 有一台出画"作废。
- 第二个问题：默认相机 `origin_type=AUTO` 走 TRACKING 模式（`offscreen_renderer.py:232-260`），`cfg.lookat` 被忽略，相机固定 distance=5 跟着 env 0 的 pelvis；env 之间一旦漂移散开就装不下。
- 修复（两件事一起做）：
  1. `scripts/replay_policy.py`：`num_envs > 1` 时设 `viewer.max_extra_envs = num_envs - 1`；
  2. 新增 `scripts/camera_fit.py`：复现 `terrain_entity.py:368-381` 的网格布局，按 hfov/vfov 与仰角分别求最小距离，切到 `WORLD` 自由相机；`--camera auto` 可回退 mjlab 原行为。
- 新参数与兼容性（旧命令不用改）：`--camera {fit,auto}` 默认 `fit`；`--camera-margin` 默认 1.5；`--camera-elevation` 默认 -25；`--camera-azimuth` 默认 90。原有参数含义全部不变。
- 实测（`outputs/videos/model_49999/960x540/cam_fit_final`，num_envs=4、960x540、400 步、S3、`--ignore-terminations`）：
  `camera={"mode":"fit","lookat":[0,0,0.65],"distance":5.109,"elevation":-25,"azimuth":90,"half_x":1.8,"half_y":1.8,"max_extra_envs":3}`；
  抽帧 t=0.2 / 3.0 / 6.0 s 均可见 4 台机器人；t=6 s 有 1 台因漂移贴近画面下缘（物理漂移，不是渲染裁剪）。
- 过程（可复盘的两次迭代）：v1 公式用 `min(vfov,hfov)` 统一求距离 → 4 env 得 6.37 m，机器人只占画面高度约 20%（`cam_fit_test`）；v2 按水平/竖直分别算 + `elevation -25` + `margin 1.5` → 5.109 m（`cam_fit_final`）。

### 二、S3 多 seed 分布（N=5，DR 开，999 帧，`--ignore-terminations`）

| seed | run | 摔倒 | 摔倒步 | 摔倒时间 s | 完成度 | MPKPE cm | R-MPKPE cm |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 101 | runs/20261114-001-s3-seed101 | 是 | 928 | 18.56 | 0.9309 | 153.4 | 22.7 |
| 102 | runs/20261114-002-s3-seed102 | 是 | 277 | 5.54 | 0.2793 | 91.6 | 34.1 |
| 103 | runs/20261114-003-s3-seed103 | 是 | 583 | 11.66 | 0.5856 | 125.1 | 11.0 |
| 104 | runs/20261114-004-s3-seed104 | 是 | 510 | 10.20 | 0.5125 | 91.1 | 12.7 |
| 105 | runs/20261114-005-s3-seed105 | 是 | 607 | 12.14 | 0.6096 | 155.5 | 12.9 |

- 摔/不摔：**5/5 摔倒**（0% 存活）。
- 摔倒时间：中位数 **11.66 s**，范围 5.54–18.56 s（排序 5.54 / 10.20 / 11.66 / 12.14 / 18.56）。
- 口径：这 5 次跑的是"真实摔倒"（关掉 termination 一路跑到 pelvis_z<0.15 持续 5 步）；与之前记录的"首次 termination 步"（380/424/652/695）不是同一个量，不可混用。
- 教学点：seed101 摔倒最晚（18.56 s）却 MPKPE 均值最高（153.4 cm）——因为它漂移累积时间最长；R-MPKPE 最高的是 seed102（34.1 cm），它 5.54 s 就被格斗动作的快速位移甩开。两者一起看才说明"漂移"和"姿态"是两件事。

## 下一步最小动作（2026-11-14 14:10）

1. 用户按**原命令**复验取景（不传任何新参数）：`--num-envs 4 --width 960 --height 540`，确认 4 台入镜。
2. 用户回答 1 个问题：seed101 的 MPKPE 均值最高（153 cm），为什么它反而是最晚摔倒的？
3. M3：写 LAB04，让用户亲手起一次训练（建议 512 env、100 iter），先预测 iter 时间与显存峰值再实测。


## 取景第二版：follow 相机（2026-11-14 15:10）—— 取代上面 14:10 的 fit 默认

- 用户反馈：4 台都能入镜了，但视角不好（俯视、机器人小、地平线在画面中间）。
- 做法改变：默认 `--camera follow`（不再默认静态 fit）。每帧用 `entity.data.root_link_pos_w`（世界系根位置）算四台机器人质心放进 `cam.lookat`，距离按当前实际散布 + `--camera-min-distance` 自适应，相邻帧做 0.75/0.25 指数平滑（避免抖动）。
  - 踩坑：第一版用 `sim.data.qpos[:, :2]` 当世界坐标，结果每个 world 的 qpos 是**相对各自 origin** 的，质心永远在网格中心、完全不跟随（`distance_max` 卡在 4.5 就是证据）。改用 `root_link_pos_w` 后才真正跟随。
- 默认参数（都可用命令行覆盖）：`--camera-margin 1.3`、`--camera-elevation -16`、`--camera-azimuth 45`、`--camera-min-distance 5.2`；`--camera fit`（静态）与 `--camera auto`（mjlab 跟随）保留。
- 实测（dance1，4 env，960x540，400 步，`cam_default_dance1`）：四台全程在画面内，跟随使机身约占画面高度 28%（≈150 px / 540 px），低机位带地平线；`follow` 距离在 4.75–5.2 m 之间自适应。
- 已知限制：S3 这类会摔倒并滑出 2 m 格子的动作，摔到靠近相机那一台仍会被画面下缘切掉（`cam_follow_final` 可见）。要更保险就 `--camera-min-distance 6.5`，代价是机器人更小。
- 新参数兼容性：旧的 `--num-envs 4 --width 960 --height 540` 不用改动，默认即 follow；旧命令行为只会更稳（都渲染 + 跟随）。


## M3-b A/B 结果（2026-11-16）—— 当前事实以此为准

- 用户跑完 LAB05：A（原奖励）`runs/20261114-007-m3b-a-finetune`，B（weight 1.0 / std 0.15）`runs/20261115-001-m3b-b-finetune`，各 4096 env x 300 iter、seed 0、从 `scratch/model_49999.pt` 续训到 50298；评估 `runs/20261115-002-m3b-eval`（5 种子 101-105，终止检测开，启动 DR 关）。
- 两个反直觉结果：
  1. 微调 300 iter（29.5M env-steps ≈ 官方 50k iter 的 0.6%）把 S3 从“5/5 摔倒、中位 11.66 s”变成“0/5 摔倒、完成度 0.999”——两组都是。但这不等于学会：root xy 误差 43/53 cm、MPKPE 44/53 cm，只有根相对姿态 R-MPKPE 5.7/6.0 cm 还算好。
  2. 把 std 0.3 -> 0.15 让根位置跟踪**变差**：root_err 中位 43.34 -> 52.72 cm（两分布 5 种子互不重叠），drift 0.06 -> 0.70 cm/s，训练侧 error_anchor_pos 0.386 -> 0.508 m（两套独立测量同向）。
- 机制：奖励核 `exp(-d^2/std^2)` 在 d≈0.45 m 处的梯度幅值随 std 收窄从 ≈1.05 掉到 ≈4.9e-3，乘权重后 ≈0.52 vs ≈0.0049（差约 100 倍）——核一窄，该项在 0.3 m 外基本失效，权重 x2 补不回来。
- 口径差异（写报告要带）：训练 `episode_length_s = 10.0`（`repos/mjlab_research/src/mjlab/tasks/tracking/tracking_env_cfg.py:315`，最多 500 步），episode 主要由 `motion_end` 截断；评估跑满 999 步 / 19.98 s。A/B 同协议可比，但训练 `Mean episode length`（186/188）不能和评估的 999 步对照。
- 配置已还原：`tracking_env_cfg.py` sha256 = `f756b4d0e76a752a928cf41a6317f1147f8316319d8774c4c3769eb1df8b9a82`（2026-11-16 核对，weight=0.5 / std=0.3）。
- 细节与判读：`runs/20261115-002-m3b-eval/README.md`；决定记录见 D13。
- 下一步（二选一，等用户定）：① LAB06 只改 weight（0.5 -> 1.5，std 保持 0.3）的同尺寸 A/B，约 25 分钟，清掉 LAB05 同时改两项的混淆；② M4 规模测试：A 配置 3000 iter（约 1.8 h），看 root 误差是否随预算下降。


## LAB06 就绪（2026-11-16 15:50）

- 用户 2026-11-16 选定方案 A：先补“只改 weight”的对照，再谈规模。
- 讲义 `docs/learning/LAB06-weight-only-ab.md`（三种假设 -> 可区分预测、4 道预测题、成本、机器状态注意），脚本 `scripts/lab06_weight_only.sh`（train A|B / eval / report；B 组校验恰好 +1/-1 行且 std 仍为 0.3；新增 gpu_samples.csv 每 2 s 采样温度/功耗/显存）。
- 报告脚本 `scripts/lab05_ab_report.py` 已参数化 `--title/--labels`，LAB05 默认输出不变。
- 自测：2026-11-16 用 64 env x 6 iter 跑通 A（77 s）、B（51 s）、eval 2 种子、report；config 已还原，sha256 = f756b4d0…b9a82。
- 用户补充的机器状态（LAB05 A/B 训练期间）：内存 7.6 GiB 总/1.8 GiB 可用、swap 已用 1.5 GiB；显存 1865/6144 MiB；GPU 72% 利用率、82/93 W、**86 °C**。结论：显存不是瓶颈，瓶颈在 CPU/内存侧与散热；跨天比迭代耗时无效，须同时记录温度与内存（脚本已自动记录）。


## M3-b LAB06 结果（2026-11-16 17:30）

- 用户 2026-11-16 跑完 LAB06（只改 weight 0.5 -> 1.5，std 保持 0.3）：训练 `runs/20261116-001-lab06-a-finetune` / `runs/20261116-002-lab06-b-finetune`（4096 env x 300 iter、seed 0、S3、从 scratch/model_49999.pt 续训、49999 -> 50298），评估 `runs/20261116-003-lab06-eval`（5 种子 101–105）。
- 结果：root 误差 41.52 (39.82–42.59) -> **25.72 (24.63–26.47) cm，-38.1%，分布不重叠**；MPKPE 42.65 -> 26.86；R-MPKPE 6.250 -> 6.103（-2.4%）；joint_rmse 0.1668 -> 0.1677（+0.5%）；yaw 误差 24.28 -> 17.48 deg；代价：tilt 误差 +14.2%、左脚滑移 +24.8%、joint_vel_rmse +5.1%。两组均 0/5 摔倒、完成度 0.999。
- 训练侧：error_anchor_pos 0.392 -> 0.2084 m，episode length 193.8 -> 199.6，迭代耗时中位 1.93 -> 2.00 s。
- 与 LAB05 合看：LAB05-A 43.34 / LAB06-A 41.52（同配置重跑 → **噪声底 ≈4%**）/ LAB05-B 52.72 / LAB06-B 25.72。据此把 LAB05 的退步归因 std 收窄、LAB06 的进步归因 weight 加大。
- 假设判定：H1（核宽塌缩）成立；H2（观测缺失）、H3（权重过载）不成立。
- 用户预测：Q1 方向对幅度低估（-38% vs 预测 5–15%）、Q2 错、Q3 可复现性对而数字错、Q4 对。
- 新决定：D14（WSL2 时钟跳变与计时口径）、D15（std 固定 0.3，只加 weight）。
- 环境问题：B 组日志里 `Iteration time` 出现 -5.7 ~ -6.2 s。原因是本机 WSL2 的 CLOCK_REALTIME 周期性 ±7.5 s 跳变（实测 +7.43/-7.94 s，周期约 5.5 s，10 s 窗口净慢约 10%；`/proc/uptime` 与 perf_counter 正常）。不影响训练与指标，只影响耗时读数。用户可自行修复（sudo hwclock -s + timedatectl set-ntp false）。
- 配置已还原并核对：sha256 = `f756b4d0e76a752a928cf41a6317f1147f8316319d8774c4c3769eb1df8b9a82`（weight=0.5 / std=0.3）。
- 下一步（待用户定）：① **M4 规模训练**（weight 1.5、3000 iter，约 1.7 h + 10 min 评估）——推荐；② LAB07（weight 2.5，300 iter，约 35 min）先确认 1.5 是否饱和。


## LAB07 就绪（2026-11-16 19:10）

- 用户在 LAB06 之后要求“再做严谨一点的对照”：把 weight 从 0.5 / 1.5 两点扩成 **0.5 / 1.0 / 1.5 / 2.5 四点**（std 全部固定 0.3），之后再进 M4。
- 设计：四点才能看出曲线形状（单调下降 / 先降后平 / U 形），直接决定 M4 用哪个权重；同时 w1.0/std0.3 可与 LAB05-B（w1.0/std0.15）直接对照，把 LAB05 的混淆彻底算清。
- 只需两次新训练（w1.0、w2.5），w0.5 与 w1.5 复用 `runs/20261116-001/002` 的训练与 `runs/20261116-003-lab06-eval` 的评估。成本约 35 min。
- 新产物：讲义 `docs/learning/LAB07-weight-sweep.md`（曲线三形状表、4 道预测题、操作步骤、读图顺序、坑表、通过标准、还原）、脚本 `scripts/lab07_weight_sweep.sh`（train <weight> / eval / report；校验“与 LAB06-A 快照恰好 +1/-1 行、改的行含 weight=、weight 等于传入值、std 仍 0.3”）、汇总器 `scripts/lab07_sweep_report.py`（多臂表 + 曲线表 + 逐种子表 + sweep.csv + sweep.png，matplotlib 3.11.2）。
- 自测：2026-11-16 用 64 env x 6 iter 跑通 train 1.0 / train 2.5 / eval 2 种子 / report 四臂汇总（selftest 数值无意义，只验证管线），config 已还原，sha256 = f756b4d0…b9a82。
- 已知边界：每个臂只训练 1 个 seed，训练侧噪声未量化；评估噪声底 ≈4%，相邻两档差 <4% 只能写“不可分辨”。这些已写进汇总器的“读数提醒”。


## LAB07 结果：权重扫描（2026-11-16 20:05）

- 用户跑完 LAB07（四点 0.5 / 1.0 / 1.5 / 2.5，std 固定 0.3）：新训练 `runs/20261116-004-lab07-w10-finetune`（墙钟 629 s）、`runs/20261116-005-lab07-w25-finetune`（643 s），评估 `runs/20261116-006-lab07-eval`（5 种子 × 4 臂）；w0.5 / w1.5 复用 LAB06 的 run 与 eval。config 已还原，sha256 = f756b4d0…b9a82。
- 结果：root xy 误差 41.52 / **30.86** / **25.72** / **22.95** cm（w0.5 / w1.0 / w1.5 / w2.5），相对上一档 −25.7% / −16.7% / −10.8%（**单调下降、边际递减，地板 ~20 cm**）；R-MPKPE 6.25 / **5.98** / 6.10 / 6.45（**1.0 触底，2.5 超出 4% 噪声**）；joint_vel_rmse 1.22 / 1.24 / 1.28 / 1.33；左脚滑移 111.9 / 99.6 / 139.7 / 159.5；tilt 4.24 / 4.81 / 4.84 / **4.04**（2.5 最好）；yaw 24.28 / 17.99 / 17.48 / 19.88。四臂全部 0/5 摔倒、完成度 0.999。
- 训练侧 error_anchor_pos 0.392 / 0.2738 / 0.2084 / 0.1695 m（随权重单调下降）；episode length 193.8 / 184.5 / 199.6 / 166.9（2.5 明显变短）。
- 用户预测：Q1 形状与机制方向对（但“最先受影响的是朝向”不准）、Q2 错（tilt 不是灵敏探针，2.5 反而最好）、Q3 对（−25.7% > −16.7%）、Q4 决策规则对。
- 新决定：D16——**M4 用 weight 1.5**；不做 3.5 档；tilt 不作为代价探针（用 R-MPKPE / joint_vel_rmse / 滑移）。
- 判读细节与 5 条局限：`runs/20261116-006-lab07-eval/README.md`。
- 下一步：M4（weight 1.5、3000 iter、4096 env、seed 0、S3，约 1.7 h + 10 min 评估）。

## M4 就绪（2026-11-16 20:15）

- 新建 `docs/learning/LAB08-m4-scale.md`（H1 预算不足 / H2 配置到顶 / H3 过拟合退化 + 4 道预测题 + 四步命令 + 三条读数硬规则 + 卡住对照 + 通过标准）。
- 新建 `scripts/m4_scale_train.sh`：`train`（3000 iter、save 500、校验 weight=1.5 且相对 LAB06-A 恰好 +1/-1 行、墙钟用 /proc/uptime）、`eval`（5 种子评估 model_52998.pt）、`report`（复用 lab07_sweep_report.py，臂标 300 / 3000）。
- `scripts/lab07_sweep_report.py` 增 `--xlabel`（表头/横轴/标题可覆盖，M4 用 "training iterations"），LAB07 默认行为不变。
- 自测：64 env × 40 iter 62 s 通过、ckpt 齐全、eval 单种子通、report 两臂并表出图；config 已还原 sha `f756b4d0…b9a82`。
- 待用户执行（约 1.7 h + 10 min）：写 `docs/learning/LAB08-prediction.md` -> 改 weight=1.5 -> `train` -> `eval` -> `report`。

## M4 结果：300 vs 3000 iter（2026-11-17）

- 训练 `runs/20261117-001-m4-w15-finetune`（4096 env × 3000 iter，49999 → 52998，seed 0，weight 1.5，真实墙钟 6412 s，1.99 s/iter 中位，142/3000 负值迭代 = D14）。
- 评估 `runs/20261117-002-m4-eval`（5 种子）：root xy 25.72 → 3.90 cm（−84.8%）、p95 76.11 → 9.19、R-MPKPE 6.10 → 3.66、MPKPE 26.86 → 5.64、joint_rmse 0.1677 → 0.1168、yaw 17.48 → 11.36、滑移 139.7 → 91.3；tilt 持平（噪声内）；两臂 0/5 摔。H1 成立、H2/H3 否。
- 泛化探针 `runs/20261117-003-generalization-probe`（探索性 n=1）：同 ckpt 换未见窗口 `fight1_s3_120s_20s.npz` 完成度 0.101（24 次 ee_body_pos reset、最长 2.02 s）、换未见片段 S2 0.024；官方 ckpt 在未见窗口 0.016。→ 3.90 cm 是 in-distribution 特化，不是泛化。
- 新数据（冻结流水线生成，LAFAN1 不公开分发）：`data/processed/fight1_s3_120s_20s.npz`（999 帧，sha256 4aac9984…）、`data/processed/gmr/fight1_s3_120s_20s.csv|.pkl`。
- 新决定 **D17**：报提升必须标注 in-distribution / held-out；换片段评估不得用 root 误差给频繁 reset 的 rollout 排序；M5 须写成“对特化策略的扰动”。
- 用户预测判分：Q1 方向对幅度保守（预测 10 cm / 实测 3.90）、Q2 错（R-MPKPE 反而 −40%）、Q3 口径混淆（训练侧 error_anchor_pos 是 3D + 抽帧 + 噪声，实测 0.114 而非 0.05）、Q4 前提错但排查链合理。
- 下一步：LAB09 把泛化探针正式化（5 种子 × 2 片段 × 2 策略）；之后 M5 扰动协议（双策略）。

## LAB09 就绪（2026-11-17）

- 讲义 `docs/learning/LAB09-generalization.md`：三片段（train / 同片段未见窗口 / 未见片段）× 两策略（官方 / M4 model_52998），讲清 in-distribution 与 held-out 的区别。
- 脚本 `scripts/lab09_generalization_probe.sh`（run / report，默认 6 组合 × 5 种子 = 30 次评估 ≈ 20 min）+ `scripts/lab09_report.py`（D17 reset-guard：中位 reset > 5 的格把 root / pose 误差写成 n/a†）。
- 自测：2 组合 × 1 种子通过；report 正确把官方-heldout 那格标为 n/a†（完成度 0.016、reset 70、终止全 ee_body_pos）。

## LAB09 结果：泛化探针（2026-11-17）

- `runs/20261117-004-lab09-generalization`（6 组合 × 5 种子，1136 s）：
  - m4 策略：train 完成度 0.999 / root 3.88 cm；held-out 窗口 0.101（最长 2.02 s）；未见 S2 0.025（0.50 s）。
  - 官方策略：train 0.333 / root 82.83 cm（最长 6.66 s）；held-out 窗口 0.016（0.32 s）；未见 S2 0.013（0.26 s）。
  - 30 条 rollout 全部无摔倒判定，终止原因只有 `ee_body_pos` / `motion_end`。
- 结论：M4 的 3.90 cm 是 in-distribution 特化（换窗口 −90% 完成度）；两条策略在未见片段上都只有 0.3–0.5 s 存活。
- 口径澄清（D18）：11-14 的“官方 S3 5/5 摔”是终止关；“0/5 摔”是终止开、被 ee_body_pos 先行重置，两者是同一失败的不同阶段。
- 用户预测：Q1 数值对（借用了探索数据）、Q2 对、Q3 对、Q4 方向对但缺 held-out 数字与 in-distribution 标注。
- 下一步：M5 受控扰动（对象 = 特化策略 model_52998，官方作对照；世界系 ±x/±y × 3 档冲量 × 5 种子）。

## M5 就绪（2026-11-17）

- 讲义 `docs/learning/LAB10-m5-perturbation.md`；脚本 `scripts/m5_perturb.sh`（run/report）+ `scripts/m5_report.py`。
- 设计：torso_link 世界系恒力 0.2 s（8.00–8.20 s），档位 j30/j60/j120 = 30/60/120 N·s = Δv 0.90/1.80/3.60 m/s（整机 33.34 kg，g1.xml 30 body 求和）；4 方向 × 3 档 × 5 种子 = 60 次评估 ≈ 40 min；基线复用 LAB09 `m4_train`。
- `scripts/eval_tracking.py` 追加 4 个默认关闭的扰动参数（v2.1，走 `write_external_wrench_to_sim`）；回归验证：不加参数时 seed101 复现 LAB09 的 3.98 cm / 0.999 / 1 reset。
- 单种子标定：12 N·s 无感、60 N·s 后 0–1 s 28.6 cm 后恢复、120 N·s 在 8.18 s 触发 reset（完成度 0.591）→ 三档正好跨在阈值两侧。
- 脚本自测：2 组合 × 1 种子通过，报告 † 标记（扰动窗口内 reset 时误差不可比）生效。

## M5 结果：受控外力扰动（2026-11-18）

- `runs/20261117-005-m5-perturb`（12 格 × 5 种子 = 60 次评估，基线 LAB09 m4_train）：
- 终止阈值：+y ≤0.90 m/s（j30 就崩）；−x、−y 落在 0.90–1.80 m/s；+x 落在 1.80–3.60 m/s（j60 抗住、j120 崩）。
- 恢复质量（未终止格）：+x j30 后 0–1 s 13.2 cm → 1–2 s 5.3；+x j60 28.1 → 9.5；−x j30 38.3 → 25.3（慢）；−y j30 54.4 → 34.7（最慢）。
- 终止全部发生在 8.14–8.62 s，即推力窗口结束后 0–0.4 s（≤20 步），没有“踉跄后站稳”的过程。
- 口径见 D19：终止格完成度 0.57–0.59 是预算伪影；抗扰结论只对特化策略 + 该片段 8.0 s 成立。
- 工具 bug：首轮 −x 因 argparse 把 `-150,0,0` 当选项而整组失败，已修（`--perturb-force="$vec"` + `M5_RUN_DIR` 追加），补齐后重跑 report。
- 下一步：M6（docs/REPORT.md + configs/perturb_protocol_v1.json + outputs/figures + 8 次提交）。

## M6 完成：报告与 8 次提交（2026-11-18）

- `docs/REPORT.md`（11.6 KB）：一句话结论 + 设置与口径 + 5 组结果表（官方基线 / 权重扫描 / 规模 / 泛化 / 扰动）+ 6 条关键发现 + 6 条局限 + 复现命令 + 许可。
- `configs/perturb_protocol_v1.json`：M5 协议（body=torso_link、世界系、0.2 s 窗口、30/60/120 N·s、4 方向、种子 101–105、评估口径）。
- `outputs/figures/`：`m5_perturbation.png`、`weight_sweep_lab07.png`、`m4_scale_300_vs_3000.png`；`evidence/` 内 2 个 gif（≤1.7 MB）+ 3 张关键帧 png。
- `README.md`：新增一屏结果表（基线 / 调参 / 规模 / 泛化 / 扰动）+ 结论一句话。
- `LICENSE`（纯 MIT，copyright 2026 Overlume）+ `THIRD_PARTY_NOTICES.md`（LAFAN1 CC BY-NC-ND 不分发、mjlab Apache-2.0、GMR MIT、权重不入库）。
- `.gitignore`：`environment/*` 只放行 requirements.txt；`runs/*` 白名单放行 md/json/csv/png（不含 metrics.csv、logs、ckpt）；`outputs/videos/` 整体排除。
- 8 次提交（分支 main，已推送 origin）：60f2d86 chore → b26960b feat(eval) → 8e5c6c2 feat(retarget) → 3c1ee54 docs(lab) → 4e9fe32 feat(train) → 4e19846 feat(m4) → fd38cbe feat(m5) → 9fa1f3c docs(report)。
- 入库自检：140 个文件、`.git` 4.8 MB、无 `*.pt/*.npz/*.onnx/*.mp4`、无 metrics.csv、无 `/home/<user>`（runs 内绝对路径已改相对；文档内改为 `<workspace>`）。
- 已推送：https://github.com/Overlume/g1-motion-tracking （2026-11-18，git push --force-with-lease origin main；远端原有 GitHub 自动生成的 LICENSE 单独一次 initial commit，已由本项目 8 次提交整体替换）。提交作者 Overlume <overlume@qq.com>，历史用 git rebase --root -x "git commit --amend --no-edit --reset-author --date=<原日期>" 重写，保留原 author date。WSL 内无 git 凭据，push 时借用 Windows Git Credential Manager（credential.helper=!"/mnt/c/Program Files/Git/mingw64/bin/git-credential-manager.exe"）。
- 下一步：可选补 M5 阈值细化（+y 方向 0.45/0.60/0.75 m/s）或训练期 DR；报告与仓库已公开。

## M5 阈值细化结果（2026-11-18）

- run：`runs/20261118-001-m5-threshold-refine`（+y × {j15,j20,j25,j27} × 5 种子 = 20 次评估，墙钟 800 s，≈40 s/次）。
- 结果：0.45 m/s 0–1 s 13.48 cm、0.60 → 17.77、**0.75 → 43.05（峰值 74）**、0.81 → 53.53（峰值 105，1/5 在 10.46 s 终止）、0.90 → 5/5 终止 @8.62 s。
- 两级阈值：**0.75 m/s 跟踪崩（不终止）**，**0.81–0.90 之间开始终止**；0.81→0.90 之间是断崖，不是斜坡。
- 关键口径：本次 20 格 `fall_detected` 全为 False，终止由 `anchor_pos`（j30 seed101 @8.64 s）/ `ee_body_pos`（j60 seed101 @8.48 s）触发，**不是倒地检测**；与 `runs/20261114-001…005` 的官方策略真倒地（`fall_detected=True`）不同类，不可混写（D20）。
- 脚本：`scripts/m5_perturb.sh` 支持任意 `j<N>` 档位（`M5_TIERS`）；`scripts/m5_report.py` 加 `--tiers/--dirs`；新增 `scripts/m5_combined_plot.py` 合并粗扫+细化出图（`outputs/figures/m5_perturbation.png` 已重画）。
- 下一步：−x/−y 补 j40/j45 收窄“≥2 倍”；终止格抽 2–3 个回视频确认是否真倒地；抗扰结论若要可比较需训练期扰动。

## M5 终止格视频核对（2026-11-18）

- run：`runs/20261118-002-m5-video-check`。给 `scripts/replay_policy.py` 加 `--perturb-body/--perturb-force/--perturb-start-s/--perturb-duration-s`，按同一 ckpt（`model_52998`）、seed、力争重放 4 例（3 终止 + 1 存活）。
- 复现一致性：录像 reset 时刻与评估差 ≤1 帧——`py_j30_s101` 8.64 vs 8.62（`anchor_pos`）、`py_j60_s101` 8.48 vs 8.48（`ee_body_pos`）、`py_j27_s103` 10.48 vs 10.46（`ee_body_pos`）。
- 观察：3 个终止格在终止前 0.04–0.09 s 已跪坐/坐倒/手撑地；存活对照 `py_j27_s101` 蹲到 0.506 m、倾角 31°、踉跄后站回。
- 数值：4 例 `pelvis_z` 最低 0.425/0.546/0.524/0.506 m ≫ `FALL_HEIGHT=0.15`（`scripts/eval_tracking.py:41-42`）→ `fall_detected` 全 False。
- 结论：**终止 ≈ 跪坐倒地**；`fall_detected` 只识别平躺，不能当“是否摔倒”的判据（D20 修订）。
- 证据：`outputs/figures/evidence/m5_fall_check_{py_j30_s101,py_j60_s101,py_j27_s103,py_j27_s101}.jpg`。

- 交接记录自 2026-11-20 合并为唯一文件 `docs/handoffs/HANDOFF.md`（四份旧交接已删，D29）；仅保留在本地，不入公开仓库（`.gitignore` 第 52 行；2026-11-18 用户决定）。


## M5 姿态审计：终止分三类（2026-11-18）

- `runs/20261118-003-posture-audit`（零 GPU）：80 次 rollout（12 格粗扫 60 + +y 细化 20），只读 `metrics.csv`。
- 结果：`survived` 39 / `collapse` 10 / `upright_trip` 31。`collapse` 只出现在 +y：27 N·s 1/5（seed103）、30 N·s 4/5、60 N·s 5/5。
- `upright_trip` 覆盖 +x 120、−x 60、−x 120、+y 120、−y 60、−y 120 各 5/5；复位都在推后 0.14–0.30 s，末段姿态仍在参考附近。
- 影响：REPORT/README 的“高推力全部失稳”已改为“高推力全部被误差判罚，只有 +y 的终止是真倒地”（D21）。
- 产物：`scripts/m5_posture_audit.py`（含 4 例视频自检）、`docs/learning/LAB11-posture-audit.md`、run README。
- 下一步：6 个 `upright_trip` 格用 `--ignore-terminations` 跑推后 3 s 恢复段（LAB12，讲义与脚本已就绪，待用户跑）。


## LAB12 就绪：恢复实验（2026-11-19）

- 目的：补 LAB11 的缺口——姿态审计只能看复位前 0.4 s，31 次 `upright_trip` 的“后来”没有数据。
- 设置：6 格（+x 120、−x 60、−x 120、+y 120、−y 60、−y 120）× 种子 101–105 = 30 次，`--ignore-terminations`，推后看 3 s（窗口 8.0–11.2 s），ckpt `model_52998`、动作 S3。
- 判分：偏离 = 骨盆比参考低 ≥0.08 m 或倾角歪 ≥13°；连续 ≥10 帧（0.2 s）记崩溃；数据最后 0.5 s 回到参考附近记恢复 → `stable` / `transient` / `down`。
- 关键源码事实：`scripts/eval_tracking.py` 的 fall 判据（骨盆 <0.15 m 连续 5 步）**独立于 termination manager**，所以关掉 termination 后真倒地仍会 break，`t_end` 就是摔倒时刻（这是好事，给了“确定倒了”的硬证据）。
- 自测（`scratch/lab12-selftest`，gitignored，2 次）：`py_j120`/s101 → down（t_end 8.96 s、pelvis_min 0.094、tilt_max 172.5°、fall=True）；`nx_j120`/s101 → down（t_end 9.18 s、pelvis_min 0.089、tilt_max 149.7°、fall=True）。2 个样本不足以当结论，但提示多数 `upright_trip` 会在放宽终止后倒下。
- 产物：`docs/learning/LAB12-recovery.md`、`scripts/lab12_recovery.sh`（run/report/show，自动编号 runs/YYYYMMDD-NNN-lab12-recovery）、`scripts/lab12_recovery_report.py`（recovery.md/json）。
- 成本：30 次约 20 min。下一步：用户跑完判分，据结果决定 M5 的“抗扰”表述如何收紧（D21 可能再修订）。

## LAB12 结果：关掉终止后的 30 次（2026-11-19）

- run：`runs/20261119-001-lab12-recovery`（6 格 × 5 种子 = 30 次，`--ignore-terminations`，推后看 3 s，墙钟约 15 min；ckpt `model_52998` sha `fc8f975b…ceed9`）。
- 结果：**2 `stable` / 5 `transient` / 23 `down`**（22 次 fall 命中 + 1 次临界 +x 600 N 种子 104）。
- 分格：+x 600 N 2 稳 / 2 倒 / 1 临界；−x 600 N、+y 600 N、−y 600 N 全 5/5 倒；−x 300 N 4 恢复 + 1 倒；−y 300 N 4 倒 + 1 恢复。
- 倒地时刻中位：+y 8.94 < −y 9.06 < −x 9.20 ≪ +x（10.26/10.60 或跑满）；首次偏离 8.06–8.26 s（推后 0.06–0.26 s）。
- 关键：31 次 `upright_trip` 里 23 次是延迟倒地（74%）；M5 里 −x 60 与 −y 60 终止时刻几乎相同但恢复能力 4/5 vs 1/5，**“多快被判罚”≠“能不能站住”**（D22）。
- 合并 LAB11：80 次扰动评估最终 46 没倒 / 33 倒（倒地率 41%）。
- 产物：`recovery.md`/`recovery.json`/`README.md`（含判分与 5 条局限）、`scripts/lab12_recovery.sh`、`scripts/lab12_recovery_report.py`、`scripts/lab12_plot.py`、`outputs/figures/lab12_recovery.png`；REPORT 新增 §2.5.3，README 结果表同步。
- 用户预测 0.5/5（Q4 半分），判分与错误模式已写入 `docs/learning/LAB12-prediction.md`。
- 下一步二选一：① 补 −x/−y 的 400/450 N·s 定位“必倒”边界；② 扫施加时刻 × 步态相位（同一冲量换 7.6–8.4 s，看阈值是否随相位摆动）；之后才做训练期 DR。

## LAB13 就绪：冲量中点扫描（2026-11-19）

- 目的：LAB12 给出两点（300 N·s 有恢复、600 N·s 全倒），中间空缺；补 400/450 两档（旧标签 "400/450 N·s" 实为力；格名 j40/j45 = 200/225 N = 40/45 N·s，见 D24），把拐点夹到 1/6 区间。
- 范围：仅 −x 与 −y（+x 在 600 N·s 仍有 2/5 稳住，−x/−y 才是分界所在），4 格 × 种子 101–105 = 20 次，约 12 min。
- 复用：与 LAB12 完全相同的 ckpt（`model_52998`）、动作、推力窗口（8.0 s + 0.2 s）、终止关、判据；只改冲量与 run tag。
- 脚本：新增 `scripts/lab13_mid_impulse.sh`（薄封装，设 `LAB12_TAG=lab13-mid-impulse` 与格列表后 exec `lab12_recovery.sh`）；`lab12_recovery.sh` 新增 `LAB12_TAG`（run 目录后缀、params.txt 记 tag、report/show 按 tag 找最新目录），默认值不变。
- 自测：`ny_j40`/s101 → transient（数据结束 19.98 s、最长偏离 0.80 s、骨盆最低 0.444 m、最大倾角差 58.6°、末尾 root 10.6 cm）；证明 40 N·s（200 N）时 −y 仍可恢复，且力映射 j40→200 N 正确。自测目录已删。
- 讲义：`docs/learning/LAB13-mid-impulse.md`（含 5 道预测题：−x/−y 在 400/450 各倒几次、50 N·s 的差别能否看出、5 种子分辨率、结论表述）。
- 下一步：用户跑完判分；据 −x 与 −y 的 4 点曲线决定是否再补 500 N·s，或转去扫施加时刻 × 步态相位。

## LAB13 结果与更正：冲量中点扫描（2026-11-19）

- run：`runs/20261119-002-lab13-mid-impulse`（4 格 × 5 种子，约 12 min；ckpt `model_52998` sha `fc8f975b…ceed9`）。名义"400/450 N·s"，经 `force_of()`（`F = j/0.2`）实际是 200/225 N 力 = **40/45 N·s**；结果 17 transient / 3 down。
- 单位更正（D24）：`j<N>` = 冲量 N·s；旧文 300/600 是力值（60/120 N·s）。按冲量重排后曲线单调，旧"非单调/凹坑"作废。
- 补测：`runs/20261119-001-lab13b-true-mid`（`nx_j80 nx_j90 ny_j80 ny_j90` = 400/450 N × 0.2 s = 80/90 N·s，5 种子 × 4 格 = 20 次）→ **20/20 全倒**。
- 六点（倒/5，冲量 40/45/60/80/90/120 N·s）：−x = 0/0/1/5/5/5，−y = 0/3/4/5/5/5；两向单调，5/5 从 80 N·s 起，边界夹在 60–80 N·s；过渡区 −y 更弱（45: 3/5 vs 0/5；60: 4/5 vs 1/5）。
- 用户预测（原 LAB13 Q1–Q5，按 80/90 重判）：**2.5/5**（旧 1.5/5 作废）；Q2 对，Q1 方向对、量级估低，Q3/Q4 败于饱和，Q5 方向成立但"阈值"口径需改。
- 产物：两 run README（lab13b 新建；lab13 旧 README 顶部加更正注）、REPORT §2.5.4 重写、README 结果表、D23 更正 + D24、LAB13 讲义 §9、LAB13-prediction 重判、ARTIFACT_INDEX。
- 下一步：**LAB14 重复实验**（−y 60 与 80 N·s 各重跑 3 遍，同种子）= 30 次约 15 min，量噪声底；之后加种子给二项置信区间，再谈相位扫描与 DR。

## LAB14 就绪：重复实验测噪声底（2026-11-19）

- 目的：同种子、同配置重跑 3 遍，量出"重跑噪声底"：−y 60 N·s（300 N，4/5 倒）与 80 N·s（400 N，5/5 倒）是否可重复，60–80 的边界是否稳定。
- 设置：`ny_j60`（300 N × 0.2 s = 60 N·s）与 `ny_j80`（400 N × 0.2 s = 80 N·s），种子 101–105，各 3 遍，共 30 次，约 15 min；ckpt / 动作 / 推力窗口 / 判据与 LAB12 完全一致。
- 产物：`docs/learning/LAB14-replication.md`（5 道预测题、读数顺序、判读规则、通过标准）、`docs/learning/LAB14-prediction.md`（模板，待用户填写）、`scripts/lab14_replicate.sh`（run/report/show，每遍写 `<run>/rep<N>/`）、`scripts/lab14_compare.py`（顶层 `replication.md/json`：每格×每遍计数、逐种子矩阵、噪声判定、与 LAB13 基线对照）。
- 判读规则（写死）：倒地数完全一致 → 60/80 两端效应可重复，进 LAB15；差 1 个种子（20%）→ 正好在 5 种子分辨率上，不能判；摆动 ≥2 个种子 → 噪声主导，改"概率 + 二项置信区间"，种子补到 ≥20/格。
- 口径不一致（已确认，回填时全docs修）：旧文档把这两档写成 "300 / 400 N·s"；`scripts/lab12_recovery.sh` 的 `force_of()` 是 `F = j / 0.2`，`configs/perturb_protocol_v1.json` 也写明 j60 = 300 N = 60 N·s，故实际是 300 N / 200 N 各 0.2 s = 60 / 40 N·s。
- **重排后的结论（已被 LAB13b 补测确认）**：冲量 40/45/60/80/90/120 N·s 上 −x = 0/0/1/5/5/5、−y = 0/3/4/5/5/5，两向**单调**；5/5 从 80 N·s 起，边界夹在 60–80 N·s。旧"凹坑"是错标假象（D23 更正 → D24）。
- 自测：`scratch/lab14-selftest2`（已删）`ny_j80`/seed101 走完整链路 → down、`force_n = −400 N`，与 LAB13b 同格同种子一致；更早的 `ny_j40` 链路自测（transient、最长偏离 0.80 s）只验证过旧格。汇总脚本另用复制目录 + 人工改动验证了"差 1 个种子"分支。1 个 rollout 不构成结论。
- 待用户执行：先写预测，再 `bash scripts/lab14_replicate.sh run`。
- **2026-11-19 已执行（用户跑、智能体判读）**：`runs/20261119-001-lab14-replicate`，3 遍 × 2 格 × 5 种子 = 30 次，16:48–17:03。
  `ny_j60` = 4/4/4（101/103/104/105；102 始终 transient），`ny_j80` = 5/5/5 → 倒地数、倒地种子集合、transient 归属三遍完全不变。
  数值层有位级抖动（骨盆最低 ±1.1 cm、末尾 root ±3 cm、最长偏离 ±0.34 s），但不足以翻转判定。
  结论：**重跑噪声（判定层）= 0 个种子**；M5 各格 20% 差别是种子抽样差异；"再跑一遍"不能提升分辨率，只能加种子。新增 D25。
  产物：run README、`replication.md/json`、REPORT §2.5.5、D25、判分 3.0/5。
- 已知缺口：lab13b 与 lab14 的逐次原始文件（`<cell>/seed<S>/{metrics.csv,eval.log}`）受 `.gitignore:24 runs/*/*` 排除，只在本地；
  lab13b 的子目录在 2026-11-19 被清掉，可用 `LAB12_RUN_DIR=runs/20261119-001-lab13b-true-mid ...` 重跑 20 次补齐（约 12 min）。

## LAB15 就绪：边界两格 20 种子（2026-11-20）

- 目的：LAB14 已证重跑噪声（判定层）= 0，故 4/5 与 1/5 的差别是抽样；但 5 种子的 95% CI 大面积重叠（4/5 = [28%, 99%]，1/5 = [0.5%, 72%]），「−y 更脆」说不清。加种子到 20 才把分辨率压到 5%。
- 设置：`nx_j60 ny_j60 nx_j80 ny_j80` × 种子 101–120 = 80 次，约 40–50 min；终止关、推后 3 s、判据同 LAB12。
- 命令：`bash scripts/lab15_boundary20.sh run`（run/report/show）；统计 `scripts/lab15_report.py` 写 `<run>/boundary20.{md,json}` + `outputs/figures/lab15_boundary20.png`。
- 读数顺序（写死）：① N 列必须全 20；② 101–105 子集必须复现旧值（nx_j60 1/5、ny_j60 4/5、两个 80 档 5/5），否则先查环境；③ 每格 k/20 + CP 95% CI；④ Fisher 精确检验（60 档两向、80 档两向、同向 60 vs 80）；⑤ 图。
- 通过标准：80 次完成、四格 CI 写出、两个关键 Fisher p 给出、结论句带 N/CI/协议限定。
- 自测：`scratch/lab15-selftest`（已删）`ny_j80` × seed101/102 = 2/2 down，report 输出 `[16%, 100%]`、图正常 → 链路通。

## LAB15 结果：两向边界不同，判定在边界会翻转（2026-11-20）

- run：`runs/20261120-001-lab15-boundary20`，4 格 × 20 种子 = 80 次，墙钟 2390 s（39.8 min），协议同 LAB12。
- 结果：60 N·s（300 N）−x **6/20**（30%，CI 12–54%）、−y **19/20**（95%，75–100%）；80 N·s 两向均 20/20（83–100%）。Fisher `-x60 vs -y60` **p = 3.9e-5**；`-y60 vs -y80` p = 1。
- 结论 1（D26）：两向边界不同——−x 过渡在 60→80，−y 过渡在 45→60；「5/5 全倒从 80 N·s 起、边界 60–80」作废，只对 −x 成立。
- 结论 2（D27）：判定层并非处处零变化——101–105 子集里 `nx_j60` seed102 由 transient 翻成 down（数值抖动跨过判据）。边界格的 k/N 要带「±1 个种子的判定不可复现成分」。
- 产物：run README、`boundary20.md/json`、`outputs/figures/m5_impulse_sweep.png`（60/80 换成 20 种子点）、REPORT §2.5.6、D26/D27、判分 2.0/5。
- 下一步候选（LAB16）：**边界格判定翻转率**——`nx_j60`/`ny_j60` 各再跑 2 遍（80 次，约 40 min），统计 20 个种子里有多少个分类会翻；先量翻转率，再谈加种子收紧区间。

## LAB16 结果：边界格判定翻转率（2026-11-20）—— 当前事实以此为准

- run：`runs/20261120-002-lab16-fliprate`（`nx_j60`/`ny_j60` × 种子 101–120 × 3 遍 = 120 次判定；rep1 引用 LAB15，rep2/rep3 新跑 80 次，墙钟 2567 s ≈ 42.8 min）。
- `nx_j60` 逐遍 k = **6 / 6 / 5**，二进制翻转 **4/20（20%，CI 6–44%）**；核心必倒 {104, 111, 112, 119}，摆动 {102, 113, 115, 116}。
  101–105 子集 rep2/rep3 回到 **1/5**（与 LAB12 一致）→ **LAB15 的 6/20 偏高约 1 个种子**，应写「5–6/20（25–30%）」。
- `ny_j60` 逐遍 k = 19 / 18 / 18，翻转 **1/20（5%，0–25%）**；仅 seed116 摆动，102 三遍 transient → 写「18–19/20（90–95%）」。
- 两向差异不因翻转失效：区间端点重算 Fisher 5/20 vs 19/20 **p = 1.0e-5**、6/20 vs 18/20 p = 2.4e-4（D26 不撤）。
- 机制（D28）：4 例翻转为 **rollout 级双稳态**（一遍摔到骨盆 0.06–0.13 m，另一遍没崩到 0.43–0.48 m），1 例为判据擦边（seed102，裕度 1.20 vs 0.72/0.77）。
- 产物：run README、`fliprate.md/json`、`outputs/figures/lab16_flipmatrix.png`、REPORT §2.5.7、D28、`scripts/lab16_fliprate.sh`、`scripts/lab16_report.py`、`docs/learning/LAB16-fliprate.md`（讲义）、`LAB16-prediction.md`（预测待填）。
- 下一步：P2/P3 中间点（−y 45/50/55、−x 70 N·s）现在必须按「边界格 ≥3 遍」跑；P4 四方向补齐；P6/P7 训练侧仍未开始。


## LAB17 结果：−y 的 50% 交点在 40–45 N·s（2026-11-20）—— 当前事实以此为准

- run：`runs/20261120-003-lab17-y-transition`（`ny_j45`/`ny_j50` × 种子 101–120 × 3 遍 = 120 次判定，三遍约 62 min，协议同 LAB12）。
- `ny_j45`：三遍 k = **11 / 11 / 12**（58%，CP 95% [32%, 81%]），翻转 **3/20**（102 T→D、109 T→D、115 D→T）→ 过渡区中心翻转 ≥3/20，按 D28 写区间。
- `ny_j50`：三遍 k = **15 / 15 / 15**（75%，[51%, 91%]），翻转 **0/20** → k/N 可直接用。
- 50% 交点 ≈44.3 N·s（线性插值），落在 **40–45** 之间 → −y 曲线改写为 0/5（40）→ 58%（45）→ 75%（50）→ 90–95%（60）→ 100%（80）；D26 的「过渡 45→60」收窄为 40→50（D30）。
- LAB13 的「45 = 3/5」复现：101–105 子集 rep2/rep3 = 3/5；单遍仍会少算 1 个种子。
- 产物：run README、`fliprate.md/json`、`outputs/figures/lab17_ythmids.png`、REPORT §2.5.8、D30、`docs/learning/LAB17-y-transition.md`（讲义）、`LAB17-prediction.md`（判分 2.2/5）。
- 下一步：P3（LAB18）−x 70（60 次 ≈32 min）→ P4 四向 60/80；训练侧 P6/P7 未开始。

## LAB18 结果：−x 的 50% 交点 ≈68 N·s，与 −y 差 ≈23–24 N·s（2026-11-21）—— 当前事实以此为准

- run：`runs/20261120-004-lab18-x70`（`nx_j70` × 种子 101–120 × 3 遍 = 60 次判定；三遍各约 11–12 min，合计约 35 min；协议同 LAB12）。
- `nx_j70`（70 N·s = 350 N）：三遍 k = **14 / 11 / 10**（中位 55%、均值 58.3%），单遍 CP [45.7%,88.1%] / [31.5%,76.9%] / [27.2%,72.8%] → 遍包络 **[27%, 88%]**；二进制与三分类翻转均 **4/20**（seed102、104、112、113）。
- **翻转方向全部一致**：4 个种子都是 rep1 = down → rep2/rep3 = transient，逐遍 k 单调下降（14→11→10），101–105 子集 5/5→3/5→3/5。与 LAB16/17 的混杂方向不同 → 「首遍偏倒」可能是系统性效应（未确认，需换顺序重跑），引用时给逐遍 k 与区间（D31）。
- **−x 的 50% 交点在 65–70 N·s 之间（中位插值 ≈68）**：60 = 25–30%、70 = 55%（中位）、80 = 100%；三点插值下界 65、上界 70。
- **两向交点差 ≈23–24 N·s**：−y ≈44（LAB17）vs −x ≈68 → 「两向边界不同」升级为交点位置差；形状也不同（−y 在 40→50 完成 0→75%，−x 在 60→70 才从 25–30% 到 55%，80 都打满）。
- 产物：run README、`fliprate.md/json`、`outputs/figures/lab18_x70.png`、REPORT §2.5.9、D31、`docs/learning/LAB18-x70.md`（讲义）、`LAB18-prediction.md`（判分 2.5/5）。
- 下一步：P4（LAB19）+x/+y 在 60/80 的 20 种子 × 3 遍（240 次 ≈2 h）；可选 −x 65 补点压窄交点区间（60 次 ≈32 min）；训练侧 P6/P7 未开始。

## LAB19 结果：四向边界顺序 +y < −y < −x < +x（2026-11-21）—— 当前事实以此为准

- run：`runs/20261121-001-lab19-symmetry`（4 格 × 种子 101–120 × 3 遍 = 240 次判定，2 h 4 min；协议同 LAB12）。
- 60 N·s：**+x 0/20**（20/20 stable，连 transient 都没有）、−x 5–6/20（25–30%）、−y 18–19/20（90–95%）、**+y 20/20**（100%，下界 83%）。
- 80 N·s：**+x 0/20**（1 stable + 19 transient，崩了都能恢复）、−x 20/20、−y 20/20、+y 20/20。
- 翻转：四格各 **0/20**，合计 0/80（0%，CP [0%, 5%]）；三遍判定逐格完全一致（含 101–105 子集）。
- 结论：**方向与大小同等重要**（同一 60 N·s 下 0%→100%）；**x 轴符号差最大**（80 档 0% vs 100%）、**y 轴两侧几乎对称**（+y 20/20 vs −y 18–19/20）；**「80 起全倒」对 +x 作废**（D32）。
- +x 的 down 边界在 80–120 之间（LAB12 的 120 N·s：5 种子里 2 稳 / 3 down），未定位；要定位补 px_j100。→ **LAB19b 已补：100 N·s 仍 0/20，边界收窄到 100–120（见下节，D33）。**
- 翻转 0/80 与「离边界越远越不翻」一致（k = 0 或 20 的格不翻；k 在 40–60% 的格翻 3–4/20）→ D28 三档规则有了直接对照。
- 产物：run README、`fliprate.md/json`、`outputs/figures/lab19_symmetry.png`、REPORT §2.5.10、D32、`docs/learning/LAB19-symmetry.md`（§7）、`LAB19-prediction.md`（判分 2.2/5，含参考回答）。
- 下一步：LAB20 训练期 DR（需先定协议），或先补 px_j100 定位 +x 边界；训练侧 P6/P7 未开始；P8 脚底接触校验可独立做。

## LAB19b 结果：+x 的 down 边界收窄到 100–120，且 stable 份额非单调（2026-11-21）—— 当前事实以此为准

- run：`runs/20261121-002-lab19b-px100`（`px_j100` = 500 N × 0.2 s × 种子 101–120 × 3 遍 = 60 次判定，**37 min 23 s**，协议同 LAB12；三份 params.txt 一致）。
- 三遍 k = **0 / 0 / 0**（**0/20，CP 95% [0%, 16.8%]**）；stable **8/8/7**、transient **12/12/13**；二进制翻转 **0/20**、三分类翻转 **6/20**（104/107/109/110/112/113，全 S↔T）。
- **+x 的 down 边界 >100 N·s，落在 100–120**：120 N·s 是 3/5（CI 14.7–94.7%），与 100 的上界 16.8% 刚擦边 → 50% 交点只能写「约 110–120（需 20 种子才能定）」。
- **stable 份额非单调**：60 = 20/20 → 80 = **1/20** → 100 = **7–8/20** → 120 = 2/5；力更大反而更多种子没跨过崩溃阈值，机制未验证（只作观察）。
- 四向边界顺序 **+y < −y < −x < +x** 不变（D32）；+x 是唯一在 100 N·s 仍不倒的方向。
- 产物：run README、`fliprate.md/json`、`outputs/figures/lab19b_px100.png`、REPORT §2.5.11、D33、`docs/learning/LAB19b-px100.md`（§7）、`LAB19b-prediction.md`（参考回答；本次按用户要求未判分）。
- 下一步：**LAB20 训练期 DR**（先定协议；会换 ckpt，动手前冻结当前扰动结论口径）；P7（观测加世界系根位置/速度）、P8（脚底接触校验）未开始。

## LAB20 结果：训练期 DR 加强是负结果（2026-11-22）—— 当前事实以此为准

- run：`runs/20261121-003-lab20-dr`（训练 1:35:01 / 5701 s，4096 envs，49999 → 52998，seed 0；ckpt `model_52998.pt` sha `e3747012…25b287`）。
- 只改 DR 强度：摩擦 0.2–1.4、质心 ±4/±6/±6 cm、编码器 ±0.02 rad（默认是 0.3–1.2 / ±2.5,±5,±5 / ±0.01）；其他与 M4 完全一致。
- 评估：同一轮重跑 M4 与 LAB20，2 策略 × 3 窗口 × 10 种子 = 60 次（终止开、启动 DR 关、999 步）。
  - train（S3 0–20 s）：**0.999 / 0.999**（+0.000，10/10 相同）
  - heldout（S3 120–140 s）：**0.100 → 0.018**（−0.081，10/10 更差）
  - unseen（S2 134 s）：**0.025 → 0.024**（−0.001，8 差 2 好）
- 判读：heldout 的 0.018 等于官方权重同口径的 0.016 → M4 的 0.101 更像「训练窗口邻近帧的记忆外溢」；train 不变说明不是练废；训练条件锚点误差 0.114 → 0.212、root 位置奖励 0.701 → 0.172（学会别摔、跟踪变粗）。
- 方法论事故（D34-a）：第一版评估脚本把 `pretrained/model_49999.pt`（热启动副本）当成训练产物，第一版表显示 train 0.381 / heldout 0.016 / unseen 0.014；已排除 `pretrained/` 并重跑 30 次。**评估表先核对 ckpt sha。**
- 产物：run README、`eval/lab20_eval.md|json|png`、REPORT §2.5.12、D34、`docs/learning/LAB20-dr.md`（§7）、`LAB20-prediction.md`（判分 1.9/5，含参考回答）。
- 下一步：①若要继续 DR 路线，必须先单档消融 + 强度分档，并用 LAB12 协议（60 N·s 两向 × 20 种子 × 3 遍，约 40 min）测鲁棒性；②或转 LAB21（观测加世界系根位置/速度）；③P8 脚底接触校验可独立做。

## LAB20b 结果：DR 加强的抗推收益是「退让式」，只在 -x 有效（2026-11-22）—— 当前事实以此为准

- run：`runs/20261122-001-lab20b-perturb`（2 格 × 20 种子 × 3 遍 = 120 次，**1 h 13 min 31 s**；ckpt LAB20 `model_52998.pt`
  sha `e3747012…25b287`；只换 ckpt，其余协议与 LAB15/LAB16 完全相同）。
- 结果：
  - **-x 60 N·s：6/20 → 0 / 0 / 0**（CP [0%,16.8%]），翻转 0/20，Fisher p = **0.0202**；6 个失败种子
    （102/104/111/112/113/119）三遍全部转「站住」，无一变差。
  - **-y 60 N·s：19/20 → 20 / 19 / 20**，翻转 1/20（seed116），Fisher p = **1**；seed102 三遍由「站住」变「倒地」。
- 机制：-x 的 20/20 全是 transient——骨盆最低 0.447–0.466 m（**从未触地**）、偏离 0.72–0.90 s 后恢复
  （末尾下移 3.6 cm、倾角差 3–4 度），但**末尾 root 误差中位 92.9 cm**（M4 非倒地 18.7 cm）；-y 的 20 次直接躺平
  （最大下移 0.515 m、倾角 92 度、t_end 约 9.4 s）。
- 判读：DR 加强学到的是「顺力退让、先别倒」，只在 -x 有效；这与 LAB20 的 held-out 归零、锚点误差 0.114 → 0.212
  是同一权衡的两面（D35）。**「k=0」不等于「没被推倒」**。
- 产物：run README、`fliprate.md|json`、`vs_m4.md`、`outputs/figures/lab20b_robust.png`、REPORT §2.5.13、D35、
  讲义 `docs/learning/LAB20b-robust.md` §7、`LAB20b-prediction.md`（判分 2.5/8 ≈ 1.6/5）。
- 下一步：① DR 单档消融（必须同时报失败率与扰动后误差）；② LAB21 观测加世界系根位置/速度；③ P8 脚底接触校验。

## A1 判定口径审计结果（2026-11-22，当前事实以此为准）

- 跑什么：把 LAB16/17/19/19b/20b 的 `recovery.json` 回算派生指标（只读，不跑仿真），区分「擦边型」与「退让型」transient。
- 产物：`runs/20261122-002-transient-audit/`（README + audit.md/json）、`outputs/figures/lab_transient_audit.png`、
  `scripts/lab_transient_audit.py`、`scripts/lab_transient_audit_plot.py`；REPORT §2.5.14、D36。
- 关键数：
  - +x 80 N·s（M4）：0 down、57 transient，偏离帧数 10–13（31 次恰好 10 帧）、root 中位 **4.5 cm** → 擦边，**真稳**；
    +x 60：60/60 stable、root 2.9 cm；+x 100：37 transient、root 中位 20.7 cm（最大 28.4），中间态。
  - DR 加强的 −x 60 N·s：**60/60 退让**（偏离 0.72–0.90 s、root 86.8–108.7 cm、骨盆从未触地）；
    M4 同格 transient 只有 18.2 cm（13.8–25.8）→ 同一个 k=0 在两种策略上差 5 倍 root 误差。
  - y 方向偏退让：−y 60 的 4 次 transient 全退让（root 92.3）；−y 45 的 26 次里 8 次退让（7.0–65.9 很散）。
- 结论：D32「+x 最稳」维持（补擦边限定）；D35 的「−x 收益」补量化 60/60 退让；今后报鲁棒性必须给三个数：
  倒地数、扰动后 root 误差、退让型占比（D36）。
- 局限：0.5 s / 30 cm 是事后阈值；x 方向两簇有空洞（+x ≤28 cm、DR −x ≥87 cm）故不敏感，y 方向连续分布，退让占比随阈值移动。

## LAB23 结果（DR 单档消融，2026-11-23）

- 目的：回答 LAB20（D34）留下的两个问题——「哪一档造成 held-out 崩塌」「哪一档换来抗推收益」。
- 跑什么：三个单因素臂（fric 摩擦 0.2–1.4 / com 质心 ±4,6,6 cm / bias 编码器 ±0.02 rad，其余两项回 mjlab 默认），
  训练口径同 M4/LAB20（热启动 model_49999、3000 iter、4096 envs、seed 0）。评估：nx_j60 20 种子 × 3 遍、
  ny_j60 × 1 遍、held-out S3 120 s × 10 种子。
- 产物：`runs/20261122-003-lab23-dr-ablation/`（README + lab23_ablation.md/json + arms/）、
  `outputs/figures/lab23_dr_ablation.png`、`scripts/lab23_ablate.sh`、`scripts/lab23_report.py`；
  REPORT §2.5.15、D37（D36 补注三型）。
- 关键数（nx_j60 逐遍 / 池化 / 非倒地 root 中位 / transient 型）：
  - fric **2/2/2**（6/60，10%；池化 p=0.019、逐遍 p=0.235/0.235/0.407）/ **81.2 cm** / 54/54 **漂移型**；held-out 0.018。
  - com 13/15/15（43/60，72%；p=3.6e-6）/ 89.5 cm / 17/17 漂移；held-out 0.018。
  - bias 19/19/19（57/60，95%；p=7.4e-15）/ 130.7 cm / 2 漂移 + 1 退让（骨盆最低 0.056 m = 真摔）；held-out 0.018。
  - 对照：M4 6/6/5（17/60）、root 18.2；LAB20 0/0/0、root 93.4、退让 60/60。−y 三臂全 20/20。
- 结论：
  1. **只有摩擦档降 −x 失败率**，代价是「漂移式不倒地」（被推走 81 cm）；质心/编码器档反向变差。
  2. **held-out 崩塌与档位无关**：三臂都 0.018 → 0.100 是脆弱的近邻帧记忆，任何一档 DR 加强都能清零。
  3. LAB20 的「0/60 + 60/60 退让」单档复现不出来 → 三档有**交互**，不是每档贡献一点。
  4. 训练指标（anchor 误差/root 奖励）不能预测抗推（三臂几乎相同，失败率 10/72/95）。
- 下一步：摩擦档**强度扫描**（上界 1.4/2.0/3.0），目标 ≤10% 失败率 + 非倒地 root 中位 ≤40 cm（D37 决定 4）。
- 局限：每档一个强度、单训练 seed；三型阈值事后选定；held-out 已在地板，臂间 ±0.001 不可解释。

## LAB24 结果（摩擦档强度扫描，2026-11-24）

- 目的：LAB23 的 fric 臂（0.2–1.4）把 −x 失败率降到 10%，但 54/54 非倒地全是「漂移型」（81 cm）。本实验只沿摩擦上界加深，问 2.0 / 3.0 能否把漂移压回去。
- 跑什么：f14 = 0.2–1.4（复用 LAB23 fric ckpt，不重训）、f20 = 0.2–2.0、f30 = 0.2–3.0；com/bias 回 mjlab 默认。训练口径同 M4/LAB20/LAB23（热启动 model_49999、3000 iter、4096 envs、seed 0、target iter 52998）；评估 nx_j60 × 20 种子 × 3 遍。
- 产物：`runs/20261123-001-lab24-fric-scan/`（README + lab24_scan.md/json）、`outputs/figures/lab24_fric_scan.png`、`scripts/lab24_fric_scan.sh`、`scripts/lab24_report.py`；REPORT §2.5.16、D38（D37 补注）。
- 关键数（nx_j60 逐遍 / 池化 / 非倒地 root 中位 / 三型）：
  - f14 **2/2/1**（5/60，8%）/ 82.3 cm / 55/55 **漂移**；vs M4 p 0.235/0.235/0.182。
  - f20 **10/14/15**（39/60，**65%**）/ 68.7 cm（21 个幸存者）/ 全漂移；vs M4 p 0.333/0.0256/0.0039。
  - f30 **0/0/0**（0/60）/ **18.7 cm**（p75 38.6、max 61.8）/ 39 擦边 + 21 漂移；vs M4 p 0.0202/0.0202/0.0471。
  - 对照：M4 6/6/5、root 18.2、34 擦边 + 9 stable；LAB20 0/60、root 93.4、60/60 退让。
- 结论：
  1. **非单调**：8% → 65% → 0%，不能写「摩擦越大越稳」；f20 的反常只有单训练 seed，暂不当「非单调定理」。
  2. 只有 3.0 档同时满足 D37 判据（k 0/60、root 中位 18.7 ≤40），但它仍有 21/60 漂 ≥30 cm、同 seed 三遍极差 49.5 cm → 「漂移解决」不成立。
  3. f14 复跑 5/60（LAB23 6/60）：seed119 rep3 down → transient，又一次 D28 边界翻转 → 自检容差 5–6/60。
  4. f20 逐遍 10→14→15（5 个种子 rep1 T → 后两遍 D）→ **k 在 40–70% 时 3 遍不够**，过渡区须报逐遍极差或加到 5 遍。
- 下一步：LAB25 —— (a) f20/f30 各复训 2 个 seed 判「非单调」真假；(b) 3.0 档复测 ny_j60 与 −y 过渡区（D38 决定 6）。
- 局限：每档 1 个训练 seed；f30 的 k=0 是「擦边 + 漂移」混合；评估仍单动作单时刻。

## LAB25 结果（摩擦上界收敛，2026-11-25）

- run：`runs/20261124-001-lab25-converge`（训练 2026-11-24 14:48–19:15，评估到 21:29；训练 4 h 26、评估 2 h 15）。
- 表（nx_j60，20 种子 × 3 遍；root 为池化中位）：
  - M4 6/6/5、root 18.2；f20 seed0 10/14/15（65%）、root 68.7；**f20 seed1 5/5/4（14/60，23%）、root 71.4**；
  - f30 seed0 0/0/0、root 18.7；**f30 seed1 1/3/3（7/60，12%）、root 27.9**。
  - f30 的 −y：ny_j60 **20/20/20**（M4 55/60）；ny_j45 **0/0/0**（M4 34/60，p<1.5e-4），但 49/60 退让、root 87.2。
- 结论：
  1. **f20 的 65% 是 seed0 离群**：换 seed 后 23%，与 M4 无差别；两个 seed 一致的是跟踪代价（root ≈70 cm、非倒地全漂移）。
  2. **f30 的 0/60 只部分复现**：12%（1/3/3），rep2/3 越线，vs M4 不显著 → 不能写「3.0 档压到 0」。
  3. **3.0 档确实改 −y**：45 N·s 0/60（退让型），60 N·s 仍 100% → 「DR 只对 −x 有效」「−y 无收益」作废（D39）。
  4. −y 的 50% 交点从 ≈44（M4）推到 **45–60 之间**（未定位）。
  5. 训练 seed 方差 ≥ 档位效应：档位比较至少 2 个训练 seed（D39）。
- 下一步：LAB26 补 −y 50/55 定位交点（零训练，≈1 h）；或补 f20/f30 seed2 给档位效应区间。
- 局限：每档仍 2 个训练 seed；−y 只有 45/60 两端点；训练墙钟受 GPU 竞争影响。

## LAB26 结果（−y 50/55 N·s，2026-11-25）

- run：runs/20261125-001-lab26-y-f30-mid；零训练，复用 LAB24 f30 ckpt（sha 1119f986…455ba0）；120 次 = 2 格 × 20 种子 × 3 遍，**63.0 min**（31.5 s/次）。
- 协议核对：三份 params.txt sha256 一致、termination OFF、push 8.0 s + 0.2 s、cells = ny_j50 ny_j55、seeds 101–120。
- 结果：ny_j50 **5/5/4（14/60，23%，CP 13.4–36.0%）**，vs M4 75% p = 0.00385/0.00385/0.00123；ny_j55 **20/19/19（58/60，97%，CP 88.5–99.6%）**。
  交点 M4 ≈44.4（自检通过）→ f30 **≈51.8 N·s（+7.4）**。
- 代价：非倒地 root 中位 45 → 87.2、50 → 110.8、55 → 120.8 cm；退让占比 49/60（82%）→ 46/46（100%）→ 2/2。
- 翻转：ny_j50 **5/20**（103 判据擦边；104/107/110/115 骨盆 0.09–0.13 ↔ 0.46–0.49 m 双稳态），ny_j55 1/20（106）；三遍 k 5/5/4 是 ±1 抵消（D40 判读 5）。
- 一句话：**3.0 档把 −y 交点延迟 ≈7 N·s，代价是「被打退 1.1 m 再站住」；天花板仍在 60 N·s 之前。**
- 文档：REPORT §2.5.18 + §3 第 14 条 + §4 第 14 条、D40、PLAN 勾选、ARTIFACT_INDEX 新节、README 结果行、讲义 §7、预测（本次未作答，参考回答已写）。

## LAB22 结果（参考动作脚底接触 / 穿地校验，2026-11-25）

- run：runs/20261125-002-lab22-foot-contact；纯 CPU（Part A 82 s + Part B <1 s），无 GPU、无随机性。
- Part A（4 段逐帧 FK）：s3_000s（训练）**FAIL** —— 穿地 max **59.6 mm**（第 592 帧 / 11.84 s）、p99 38.6 mm、>20 mm 帧 46/999、
  接触(任一足) **34%**、双足 13%、腾空 11%、最长悬空 **3.82 s**、脚底 p50 **+2.8 cm**；s3_120s（held-out）**OK**（16.7 mm、44%）；
  s2_134s（unseen）**FAIL**（59.0 mm、25%）；dance1（官方）**FAIL**（53.3 mm，但接触 90%、脚底 p50 +0.8 cm）。
- Part B（M4 plain eval，5 种子）：offset 中位 **−1.70 ~ −1.76 cm**（均值 −1.62），p5 −4.0、p95 +1.5，|Δ|>2 cm 占 **47–48%**；
  同批 root_err 均值 3.79–4.12 cm（与 3.90 同口径）→ 策略「往下够地面」，不是悬空。
- 判读：训练参考物理不可行（悬空 2.8 cm + 穿地 6 cm + 3.82 s 双足离地），归因重定向高度标定（dance1 只飘 0.8 cm）；
  M4 的 3.90 cm root 误差含 ≥1.6 cm 参考不可行成分；完成度 0.999 只能读作「没摔、跑完」。
- 预测判分 1.5/8 ≈ 0.9/5（Q2 答 50–80% 实际 34%；Q4 方向反了；Q1/Q5 未作答）。
- 文档：REPORT §2.5.19 + §3 第 15 条 + §4 第 15 条、D41、PLAN 勾选、ARTIFACT_INDEX 新节、README 结果行、讲义 §7。

## LAB21 结果（世界系根位姿观测，2026-11-25）

- run：runs/20261125-003-lab21-world-obs；训练 **1 h 44**（15:25:37 → 17:09:54）、评估 **18.8 min**（30 次 ≈ 37.6 s/次），合计 ≈ 2 h 03。
- 协议核对：ckpt `model_52998.pt` 的 `mlp.0.weight` = (512, 166)、`obs_normalizer` mean = (1, 166)、env.yaml 有 `root_pos_w` / `root_vel_w`；其余同 M4。
- 结果：train 0.999 ± 0.000（10/10 相同）；held-out **0.100 → 0.018**（Δ −0.082，0 好 / 10 差）；unseen 0.025 → 0.038（Δ +0.013，但 R-MPKPE +1.44、root +1.71 变差）。
- 存活：held-out M4 1.98 s（第 99 帧）→ LAB21 **0.34 s（第 17 帧）**，999 步 61 次 `ee_body_pos` 终止；两策略 `fall_detected = false`、骨盆 0.81 m → 不是摔倒，是跟丢。
- 匹配视界（前 17 帧）：MPKPE 8.82 → 7.87、R-MPKPE 8.45 → 7.78、root 2.37 → 2.51 cm → 「姿态更准」是短存活假象。
- 机制：位置三维权重范数 0.120 / 0.124 / 0.220、速度 1.139 / 0.917 / 1.474、老 160 维中位 1.677 → 位置排全 166 维最后三名；新维度归一化 std 4.50（x/y，数据 0.31 / 0.58）、其余 ≈0.97（初始值），count 继承 5.21e9。
- 一句话：**给 actor 塞原始世界坐标没换来泛化，反而把 held-out 打到 LAB20 的 0.018；模型实际只用了世界系速度。**
- 文档：REPORT §2.5.20 + §3 第 16 条 + §4 第 16 条、D42、PLAN 勾选、ARTIFACT_INDEX 新节、README 结果行、讲义 §7、预测判分 4.5/8 ≈ 2.8/5。

## LAB27 结果（多片段联合训练，2026-11-26）

- run：runs/20261125-004-lab27-multiclip；训练 **1 h 43 min 47 s**（18:15:01 → 19:58:48，单段无续训）、评估 80 次 ≈50 min。
- 协议核对：ckpt `model_52998.pt` sha **8745f96e**…**125dac**；packed 目录 `motion_ends = [999 1999]`、env.yaml 的 `commands.motion.motion_file` 指向 `runs/…/motion_packed`；其余同 M4。
- 地面校正：dance1 0–20 s 穿地 32.9 → **3.5 mm**（p99 0.8）、60–80 s 9.9 → **5.9 mm**（p99 2.5），两次过 D41 闸。
- 结果：train 0.999 → 0.999；held-out 0.099 → **0.097**（Δ −0.003，10/10 平）；unseen 0.025 → **0.026**（Δ +0.001）；dance1 60–80 s 0.061 → **0.108**（Δ +0.046，9/10 更好，存活 61 → 108 帧）。
- 代价：train MPKPE 5.65 → 7.51 cm（+33%）、root 3.86 → 6.04 cm（+56%）；held-out 的误差「变好」是更快被终止的假象（reset 23.5 → 40.3）。
- 一句话：**多片段训练买到的是「多记一段」（dance 家族涨），不是泛化（held-out/unseen 持平），代价是训练片段精度。**
- 文档：REPORT §2.5.21 + §3 第 17 条 + §4 第 17 条、D43、PLAN 勾选、ARTIFACT_INDEX 新节、README 结果行、讲义 §7、预测改为参考答案。

## LAB28 结果（窗口距离曲线，2026-11-27）

- run：runs/20261126-001-lab28-window-curve（零训练，120 次，1 h 15 min 40 s，37.8 s/次；4 个新窗口均过 D41 闸）
- 目的：LAB27 的跨窗口增益能延伸多远 → 记忆的「作用半径」
- 完成度（M4 → LAB27，逐种子 好/差/平）：0 s 0.484 → **0.999**（+0.515，10/0/0）；20 s 0.070 → **0.244**（+0.174，10/0/0）；40 s 0.115 → **0.055**（**−0.060**，0/10/0）；60 s 0.061 → 0.108（+0.046，9/0/1）；80 s 0.191 → **0.309**（+0.118，10/0/0）；100 s 0.064 → 0.101（+0.037，10/0/0）
- 形状：**非单调**（属 (C)）→ 记忆没有可测的时间半径；Spearman(距离, Δ) = −0.600（p=0.208, n=6）
- 机制：①完成度被窗口难度污染（M4 基线 0.061–0.484，0 s 窗最慢 4.01 rad/s）；②首段对齐 MPKPE 才可比：10.5→3.5 / 15.4→4.0 / 13.9→14.5 / 17.8→15.4 / 35.0→11.7 / 11.2→10.3；③整段 MPKPE 在 4/6 窗口「变差」是存活更长假象；④内容新颖度 vs Δ 的 ρ = −0.886（p=0.019，探索性）
- 一句话：**加数据能带来跨窗口增益，但增益不随距离单调衰减、更像内容相似；下一步「全段覆盖训练」（LAB29）对照「覆盖 vs 相似」**
- 文档：REPORT §2.5.22 + §3 第 18 条 + §4 第 18 条、D44、PLAN 勾选、ARTIFACT_INDEX 新节、README 结果表、讲义 §7

## LAB29 结果（全段覆盖训练，2026-11-29）

- run：runs/20261127-001-lab29-cover（训练 1 h 36 min 15 s、评估 90 次 56 min 12 s、总 ≈2 h 39；run 501.8 MB）
- 协议：7 段（fight1 S3 0–20 s 999 帧 + dance1 六窗口各 1000 帧，motion_ends [999 … 6999]）× 3000 iter × 4096 envs × seed 0，热启动 model_49999；ckpt sha 8958ecbb…ca0a53d
- 完成度（M4 / LAB27 → LAB29）：train 0.999（不变）；heldout 0.099 / 0.097 → **0.094**；unseen 0.025 / 0.026 → **0.065**（10/10）；dance1 六窗口全部 **0.999**（**in-sample**，这六段就是训练数据）
- 精度：train MPKPE 5.65 → 7.51 → **17.75 cm**、root 3.86 → 6.04 → **16.49 cm**；六窗口 0.999 但 MPKPE 7.1–9.8 cm
- 一句话：**能记住 7 段（完成度不摊薄），但精度被摊薄、同动作未见窗口不迁移；跨动作 unseen 只多撑 40 帧且更飘。覆盖率判据必须留 held-out 窗口（本轮判据 in-sample，作废为记忆上限证据）。**
- 文档：REPORT §2.5.23 + §3 第 19 条 + §4 第 19 条 + §7 第 6 条、D45、PLAN 勾选、ARTIFACT_INDEX 新节、README 结果行、讲义 §7、预测参考回答

## LAB30 结果（留两窗训练，2026-11-29）

- run：runs/20261129-001-lab30-loo（训练 1 h 32 min 17 s、评估 90 次 55 min 28 s、总 ≈2 h 33；477 MB，train.log 417 MB 已忽略）
- 协议：5 段（fight1 S3 0–20 s + dance1 0/20/60/100 s，motion_ends [999 1999 2999 3999 4999]），**丢掉 40–60 / 80–100 s**；3000 iter × 4096 envs × seed 0，热启动 model_49999；ckpt sha 4a37cec3…f15c644fcd
- 完成度：留出窗 **0.999 / 0.999**（10/10），Δ **+0.884 / +0.690**；四个训练窗自检 0.999；fight1 train 0.999 / heldout 0.092 / unseen **0.124**
- 精度：留出窗 MPKPE **20.8 / 21.1 cm**、root 19.8 / 20.1（训练窗 6.4–9.4 / 5.2–8.4，**2.5 倍**）；同视界（49/190 帧）8.5 / 9.5，好于 LAB27 13.5 / 29.5 与 M4 13.5 / 33.5
- 机制：终止判据 `anchor_pos` / `ee_body_pos` 只看 z ±0.25 m → 完成度对水平漂移不敏感；片段数（2→5）与邻接同时改变，归因未分离
- 一句话：**完成度能外溢、精度不能；「内容相似」未被单独证明 → LAB31 near vs far 等数量对照。**
- 文档：REPORT §2.5.24 + §3 第 20 条 + §4 第 20 条、D46、PLAN 勾选、ARTIFACT_INDEX 新节、README 结果行、讲义 §7、预测参考回答

## LAB31 结果（near vs far，2026-11-30）

- run：runs/20261129-002-lab31-nearfar（训练两臂各 ≈1 h 33、合计 3 h 06；评估 50 次 ≈30 min；总 ≈3 h 38；952 MB，train.log 818 MB 已忽略）
- 协议：near = fight1 S3 0–20 s + dance1 20–40 + 60–80 s；far = fight1 + dance1 0–20 + 100–120 s；都是 3 段 / 2999 帧 / 3000 iter × 4096 envs × seed 0，热启动 model_49999；都留出 dance1 40–60 s（w040）；ckpt sha near 827a48d9…1207389 / far d5a468dd…78e1ca35
- 主探针 w040：near **0.999** / far **0.999**（各 10/10），Δ = **0.000**；自检门 PASS（四段训练窗全 0.999）
- 精度：w040 MPKPE **19.1 / 20.9 cm**、root 17.9 / 20.2（自检窗 6.6–11.6，2–3 倍）；前 200 帧 14.9 / 15.2
- held-out fight1：near 0.071（15 帧）、far 0.109（104 帧）；同视界 15–17 帧 MPKPE 7.0 vs 5.9（只作观察）
- 判定：**(F) 片段数/多样性** —— 3 段就够、邻接无关；LAB27 的 2 段 0.054 → far 3 段 0.999，多出的那段离 w040 40 s → 2 → 3 段是阈值
- 一句话：**完成度在 3 段到顶、邻接不是原因；精度仍是自检窗的 2–3 倍 → 「不终止但不准」第三次出现。**
- 文档：REPORT §2.5.25 + §3 第 21 条 + §4 第 21 条、D47、PLAN 勾选、ARTIFACT_INDEX 新节、README 结果行、讲义 §7、预测参考回答

## LAB32 结果（2 段 / 2999 帧，2026-11-30）

- run：runs/20261130-001-lab32-twoseg（训练 2 h 40 min 15 s、评估 25 次 18 min 37 s、总 ≈3 h 05；476 MB，train.log 427 MB 已忽略）
- 协议：two = fight1 S3 0–20 s（999 帧）+ dance1 80–120 s（2000 帧）= 2999 帧 / 2 段；3000 iter × 4096 envs × seed 0，热启动 model_49999，终点 52998；env.yaml 与 LAB31 far 归一化后只差 run_name；ckpt sha fddbe5ea…32cb2d
- 主探针 w040：**0.302**（10/10，0.302–0.303，k = 0，CP 下界 0.000），Δ = −0.697 vs 3 段均值
- 自检：dance1 80–120 s 1.000（5/5）、fight1 0–20 s 0.999（5/5）→ PASS；held-out fight1 120–140 s 0.100（92 帧）
- 精度：w040 MPKPE 17.2 / root 16.5（302 帧口径），前 200 帧 16.5 / 16.1；自检 dance 6.9
- 判定：**(S) 段数不够** —— 2999 帧的 3 段 0.999、2 段 0.302 → 阈值是「至少 3 段」，不是总帧数
- 一句话：**光把帧数凑到 3000 不够；3 段是此处数据下的最低结构要求，数据侧到此关门。**
- 文档：REPORT §2.5.26 + §3 第 22 条 + §4 第 22 条、D48、PLAN 勾选、ARTIFACT_INDEX 新节、README 结果行、讲义 §7、预测参考回答


## LAB33 结果（误差预算完成度 QC@20，2026-11-30）

- run：runs/20261130-002-lab33-quality（零训练、零 GPU，只读历史 eval，<5 min；产物 <1 MB，全部入库）
- 定义：QC@20 = `mpkpe_cm` 与 `root_err_cm` 同时 ≤20 的步数 / 整段步数（终止后的步不进分子）；TTFB@20 = 首次越界时刻；X = 20 为主，15/25 只作趋势
- 主表 QC@20：near **0.589**（0.53–0.64）、far **0.491**（0.44–0.53）、LAB30 0.605、two 0.177、M4 0.036、LAB27 0.033；完成度仍是 0.999 / 0.999 / 0.999 / 0.302 / 0.115 / 0.054
- 自检门 PASS：two@dance1 80–120 s **0.999**、near@dance1 20–40 s **0.998**（两者全程未越界）
- 机制：TTFB@20 中位 1.7–2.2 s 首次越界，之后在 20 cm 上下反复穿越（若单向漂移，QC 最多 ≈0.11）；预算曲线 near/far @15/@20/@25 = 0.427/0.589/0.720 vs 0.266/0.491/0.705 → 差别集中在 15–25 cm 带；两种失效：M4/LAB27 早死（活着时 36%/70% 在预算内）、3 段臂与 two「活着但不准」（58–61%）
- 判定：**(C)** 精度严重虚高；Δ完成度 0.000 的 near/far 在 QC@20 上 10/10 同向 +0.098（单训练 seed，只作观察）
- 一句话：**完成度 0.999 只等于「没被 z 终止」；同口径下 3 段臂只有约一半时间在 20 cm 预算内。**
- 文档：REPORT §2.5.27 + §3 第 23 条 + §4 第 23 条、D49、PLAN 勾选 + LAB34 登记、ARTIFACT_INDEX 新节、README 结果行、讲义 §7、预测参考回答


## LAB34 结果（训练期误差预算终止，2026-12-01）

- run：runs/20261201-001-lab34-budget（3000 iter × 4096 envs × seed 0，训练 1:33:40，1.89 s/iter；ckpt model_52998 sha d723e145…；评估 25 次）
- 单因素：数据 / 迭代 / 种子 / 热启动 / 评估逐项同 LAB31 far；env.yaml diff 为空；唯一新增 = 终止项 error_budget（mpkpe 或 root_xy > 20 cm 连续 25 步，启动豁免 25 步）
- 主探针 w040（10 种子）：完成度 **0.166**、QC@15 0.024、**QC@20 0.055**、QC@25 0.090、TTFB@20 中位 0.66 s、MPKPE 18.7 / root 15.7；对照 far 0.999 / 0.266 / 0.491 / 0.705 / 1.68 s / 20.9 / 20.2；配对 Δ **−0.436，0/10 为正**
- 自检分裂：w000 **0.999 / QC@20 0.924**、w100 **0.109 / 0.031**（MPKPE 25.1、root 23.5）；held-out fight1 120–140 s 0.023 / 0.014
- 训练曲线：episode 167.4 步（3.3 s）vs far 318.3（6.4 s）；Mean reward 6.84 vs 21.46；error_budget 9.83 / iter（audit 占终止 49%）
- 机制证据：far 干净 w000 rollout mpkpe 最大 **19.46 cm、越界 0 步**（终止项不触发 → 只有它学会了）；w100 越界步 **14.3%**；把 far 放进「训练等价环境 + 新终止项」→ 平均 episode **1.92 s**、82% 被 error_budget 终止
- 离线虚拟终止屏（scripts/lab34_virtual_term.py）：w040 中位被砍到 1.4 s（20 cm/0.5 s）、5.2 s（30 cm/1.0 s）、9.2 s（35 cm/1.0 s）、10.8 s（40 cm/1.0 s）→ (X) 字面的 1.0 s / 30 cm 也不救
- 判定：**(X)** 终止过狠 / starvation（不是 (C) 的「精度没抬起来」）；硬终止线关门（D50），下一枪 LAB35 = 奖励侧
- 文档：REPORT §2.5.28 + §3 第 24 条 + §4 第 24 条、D50、PLAN 勾选 + LAB35 登记、ARTIFACT_INDEX 新节、README 结果行、讲义 §7、预测参考回答


## LAB35 结果（奖励侧 MPKPE 线性奖励，2026-12-01）

- run：runs/20261201-002-lab35-reward（3000 iter × 4096 envs × seed 0，训练 1:34:03，1.76 s/iter；ckpt model_52998 sha 67c50f04…）
- 单因素：数据 / 迭代 / 种子 / 热启动 / 终止项 / 评估逐项同 LAB31 far；唯一新增 = 奖励项 `motion_mpkpe_l1 = −mpkpe_cm/20`（weight 1.0）；env.yaml 去该项后与 far diff 为空
- 主探针 w040（10 种子）：完成度 **0.263**、QC@15 0.139、**QC@20 0.170**、QC@25 0.214、TTFB@20 3.19 s、MPKPE **15.6**、root **12.9**；对照 far 0.999 / 0.266 / 0.491 / 0.705 / 1.68 s / 20.9 / 20.2；逐种子配对 Δ QC@20 **−0.321（0/10 为正）**
- 自检门 PASS：w000 0.999 / 0.998、w100 0.999 / **0.962**（far 0.999 / 0.844）、MPKPE 6.9 / 6.3；held-out 0.097 / 0.042（far 0.109 / 0.055）
- 首段口径：每条 rollout 在 4.7–5.4 s 被 `ee_body_pos` 终止并 reset（3–4 次、0 次跌倒）；**首段 QC@20 0.687 vs far 0.492（+0.195，sd 0.066 / se 0.021 / t 9.3，10/10）**
- 逐末端 z 诊断（scripts/lab35_diag_ee.py，种子 101–105）：reward 最大 |z 误差| 全在 right_wrist_yaw_link = 0.243 / 0.260 / 0.251 / 0.247 / 0.250 m @ 4.6–5.4 s；far 0.146–0.165 m（左踝）→ 阈值 0.25 m
- 机制：奖励罚「14 body 平均」、终止看「4 末端最大」→ 平均型奖励把误差摊到单肢体，max 型终止项在那里截断（10/10 种子、5/5 诊断种子同肢体）
- 判定：**(X)**（预注册门槛「主探针完成度 < 0.30」），但与 LAB34 的 starvation 不同：训练 episode 297 步（far 318）、两个训练窗 0.999 → 是「精度换完成度」
- 文档：REPORT §2.5.29 + §3 第 25 条 + §4 第 25 条、D51、PLAN 勾选 + LAB36 登记、ARTIFACT_INDEX 新节、README 结果行、讲义 §7、预测参考回答


## LAB36 结果（奖励对齐终止：mpkpe + ee-z max，2026-12-02）

- run：runs/20261201-003-lab36-eez（3000 iter × 4096 envs × seed 0，均值 1.896 s/iter ≈1:35，ckpt sha c9db502c…）
- 单因素：数据 / 迭代 / 种子 / 热启动 / 终止项 / 评估逐项同 LAB35；唯一改动 = 奖励 `motion_ee_z_l1 = −max_{4 ee}(|z_err|)/0.25`（w 1.0）。packed 的 joint_pos/vel sha 三臂一致。
- 主探针 w040（10 种子）：完成度 **0.300**、QC@15 0.159、**QC@20 0.184**、QC@25 0.252、TTFB@20 中位 3.15 s、末段存活 **5.86 s**、MPKPE 17.9 / root 15.6 cm；对照 LAB35 0.263 / 0.170 / 4.94 s / 15.6 / 12.9，far 0.999 / 0.491 / 19.96 s / 20.9 / 20.2。
- 配对差：eez − reward **+0.014**（8/10）、eez − far **−0.307**（0/10）。
- 自检门 PASS：w000 0.999 / 0.998、w100 0.999 / **0.981**、held-out 0.108 / 0.078（far 0.055）。
- **判定 (C)**：完成度 0.300 落在 0.30–0.90；奖励把均值 max|z| 压了 25%、越界推迟约 1 s，但尖峰仍在、仍被 `ee_body_pos` 砍（3 次 reset、0 跌倒）。
- 尖峰诊断（`scripts/lab36_diag_zspike.py`，阈值临时 100 m、8 s、3 臂 × 3 种子）：far 全程 <0.20（均值 0.065–0.068、峰值 0.148–0.155）；LAB35 均值 0.107–0.130、峰值 0.41–0.68、首越 4.62–4.70 s；LAB36 均值 **0.090–0.098**、峰值 0.33–0.39、首越 **5.68–6.00 s**。
- 机制：`Episode_Reward/motion_ee_z_l1 = −0.107` vs `motion_mpkpe_l1 = −0.428`（总回报 ≈11.7–13.5）→ 该项只占 ≈1%；尖峰 1–2 步、恰在 episode 截断处，惩罚落在终止时刻学不到。越界压在参考最快帧 frame 291（t=5.82 s，13.67 rad/s）。
- 文档：REPORT §2.5.30 + §3 第 26 条 + §4 第 26 条、D52、PLAN 勾选 + LAB37 登记、ARTIFACT_INDEX、README 表、讲义 §7 实测与讲评、预测参考回答（用户未作答 → 不判分）；图 outputs/figures/lab36_eez.png。


## LAB37 结果（ee-z 权重 4.0，训练动力学崩，2026-12-02）

- run：runs/20261202-002-lab37-eez4（3000 iter，均值 1.855 s/iter ≈1:33，ckpt sha 707de7c5…）
- 单因素：唯一改动 = `rewards.motion_ee_z_l1.weight` 1.0 → 4.0；数据 / 迭代 / 种子 / 热启动 / 终止项 / 25 次评估全同 LAB36。
- 主探针 w040（10 种子）：完成度 **0.409**、QC@15 0.120、**QC@20 0.178**、QC@25 0.263、TTFB@20 中位 2.24 s、末段存活 **8.12 s**、MPKPE **21.0** / root 18.2 cm。
- 配对差：eez4 − eez **−0.006**（1/10）、eez4 − reward +0.008（8/10）、eez4 − far **−0.313**（0/10）。
- **自检门崩**：w000 0.999 / **0.686**（LAB36 0.998）、w100 **0.108 / 0.037**（LAB36 0.999 / 0.981）、held-out 0.103 / 0.073。w100 的 5 个种子全部在 1.06–2.16 s 被 `ee_body_pos` 终止（13–16 次 reset/段），诊断：**left_wrist_yaw_link** 0.244–0.250 m @1.04–2.14 s。
- 训练期已塌：Mean episode length **143–159 步**（LAB36 287–322）、Mean reward **4.65–5.31**（11.7–13.5）、`ee_body_pos` 终止 **12.2–12.8/iter**（0.67–0.88）、mpkpe_l1 −0.199、ee_z_l1 −0.158。
- **判定 (X)**：自检门 w100 完成度 0.108 < 0.95、QC@20 0.037 < 0.60。
- 机制：加权重把训练 episode 砍半、回报腰斩，策略在快片段更早顶线（left_wrist_yaw 1–2 s），精度也没换回来（MPKPE 21.0、w000 QC 0.686）；w040 的 0.409 是幸存者偏差。
- **D53：奖励侧精度路线关门**（LAB34 X → LAB35 X → LAB36 C → LAB37 X）；far（0.999 / 0.491 / TTFB 1.68 s / MPKPE 20.9 / root 20.2）锁定为交付基线。下一枪 LAB38 = far 第二训练 seed（seed 1）。
- 文档：REPORT §2.5.31 + §3 第 27 条 + §4 第 27 条、D53、PLAN 勾选 + LAB38 登记、ARTIFACT_INDEX、README 表、讲义 §7、预测参考回答（用户未作答 → 不判分）；图 outputs/figures/lab37_eez4.png。

## LAB38 结果（far 第二训练 seed，2026-12-02）

- run：runs/20261202-003-lab38-far-s1（3000 iter、墙钟 1:33:57、均值 1.88 s/iter，ckpt sha 41c6858d…）
- 单因素：唯一改动 = agent seed 0 → **1**；数据 / 奖励 / 终止 / 事件 / 25 次评估全同 LAB31 far；协议核验 **PASS**（seed=1、terminations 逐行相同、rewards 无新增项、packed sha 一致）。
- 主探针 w040 × 101–110：完成度 **0.800**、QC@15 0.371、**QC@20 0.454**、QC@25 0.518、TTFB@20 中位 4.28 s、末段存活 14.37 s、MPKPE 18.3 / root 17.0。
- **双峰**：6/10 种子完成度 0.999（QC@20 0.594–0.618）；4/10 完成度 0.301–0.702，首次终止全为 `ee_body_pos` @5.98–6.04 s（腕 z；`pelvis_z` 0.772 m，非摔倒），重放在 6.0 / 11.2 / 12.0 / 17.2 s 复发。
- 自检门 **PASS**：w000 0.999/0.995、w100 0.999/0.922（far 0.844）、held-out 0.103/0.020。
- 判定 **(X)**（完成度 0.800 < 0.90）；协议 PASS → 不是协议问题，是「0.999」不可复现。
- **D54**：交付按两 seed 报（0.999/0.491 vs 0.800/0.454；6/10 干净 0.999/0.594–0.618），不再加 seed，转交付收尾。
- 文档：REPORT §2.5.32 + §3/§4 第 28 条、D54、PLAN 勾选 + 实测、ARTIFACT_INDEX、README 表、讲义 §7、预测参考回答（用户未作答 → 不判分）；图 outputs/figures/lab38_seed.png。

## 交付收尾（2026-12-02）

- README 结果表：LAB29–LAB38 十行从「取景参数」之后搬回主表（27 行），日期改 2026-12-02；表后加「口径（2026-12-02）」blockquote（除 LAB38 均为单训练 seed；far 按两 seed 引用）。
- REPORT：§0 新增「交付状态（2026-12-02，D54）」；§3/§4 第 23 条加单 seed 限定；§5 复现命令去掉 `<ckpt>`/`<bvh>` 占位符、修正 csv_to_npz 参数（--input-file/--output-file）、加 LAB31 far 训练/评估与协议口径单条评估；§6 加「产物不入库」。
- 图与路径核对：README / REPORT / ARTIFACT_INDEX / STATE / PLAN 中 outputs/、scripts/、runs/ 引用 0 缺失；LICENSE 与 THIRD_PARTY_NOTICES.md 均在。
- 无新增实验；冻结协议（M4 ckpt、LAB12 扰动、评估种子 101–120）未动。

## LAB39 协议漂移与回归实验（2026-12-02）

- 发现（收尾核对 env.yaml）：M4 的 `motion_global_root_pos.weight` = 1.5，LAB27 起多片段臂 = 0.5（mjlab 默认）；两边 env.yaml 逐行 diff 只有这一行 + `motion_file`；原因 `scripts/lab27_multiclip_train.py` 未覆盖该权重（D55）。
- 影响：约 20 处「其余全同 M4」少这一项；near/far、two/3 段、LAB34–37、LAB38 两 seed 的内部对照不受影响；D53 不覆盖本次恢复。
- 工具（已就绪）：`scripts/lab27_multiclip_train.py` 新增 `--root-weight`；`scripts/lab39_protocol.sh`（far15，build/train/eval/report/status）+ `scripts/lab39_report.py`（三臂 + 协议核验 + (A)/(B)/(C)/(X)）+ 讲义 `docs/learning/LAB39-root-weight.md`、`LAB39-prediction.md`。
- 预注册判据：门 = w000/w100 完成度 ≥0.95 且 w100 QC@20 ≥0.60、w040 完成度 ≥0.90，不过 → (X)；过门后 QC@20 ≥0.62 → (A)、0.52–0.62 → (B)、<0.52 → (C)；基线 far s0 0.999 / 0.491 / 1.68 s、far s1 0.800 / 0.454 / 4.28 s。
- 待用户执行：build → train（≈1 h 40）→ eval（≈25 min）→ report。

## LAB39 结果（协议回归：root 权重 1.5，2026-12-02）

- 单因素：唯一改动 = `motion_global_root_pos.weight` 0.5 → **1.5**（M4 的值）；数据 / 3000 iter / 4096 envs / seed 0 / 热启动 / 终止项 / 25 次评估全同 LAB31 far；协议核验 **PASS**（seed 0、terminations 逐行相同、rewards 仅该权重不同、packed sha 一致）。
- 主探针 w040 × 101–110：完成度 **0.627**、QC@15 0.232、**QC@20 0.311**、QC@25 0.361、TTFB@20 中位 3.74 s、末段存活 10.76 s、MPKPE 20.4 / root 18.7（far 0.999 / 0.491 / 20.9 / 20.2）。
- 逐种子：3 个干净（101/104/108，QC@20 0.581–0.627）；7 个在 **6.0 s**（步 301–304）被 `ee_body_pos` 终止（reset 后 6.1 s 复发），`pelvis_z_min` 0.612–0.625 m（非摔倒）；far 同窗口 0/10、far seed 1 是 4/10。
- 训练窗反而更好：w000 0.999/0.998（MPKPE 7.7 / root 6.4，far 8.8 / 7.9）、w100 **0.999/0.948**（11.6 → 7.0、10.4 → 5.5）；held-out 0.112/0.083（MPKPE 19.9 → 14.3，存活仍 2 s）。
- 判定 **(X)**：门「w040 完成度 ≥0.90」不过（0.627），QC@20 也低于 (C) 线 0.52 → 1.5 不采纳，交付保持 far 0.5 两 seed（D56）；D55 的漂移记录保留，但「0.49 是因为 0.5」被否掉。
- 训练：3000 iter、墙钟 **6196 s（1:43:16）**、均值 2.07 s/iter、终值 Mean episode 305.5 步 / reward 23.43、ee 终止 0.29/iter；ckpt sha **b5652e9b**；评估 25 个 summary.json。
- 文档：REPORT §2.5.33 + §3/§4 第 29 条、D56、PLAN 勾选 + 实测、ARTIFACT_INDEX、README 表与口径、讲义 §7、预测参考回答（用户未作答 → 不判分）；图 outputs/figures/lab39_root_w15.png。

## 项目结项（v1.0，2026-12-03）

- 结项决定 **D57**：冻结交付基线 LAB31 far 两 seed（0.999 / 0.491 / 1.68 s 与 0.800 / 0.454 / 4.28 s）、LAB12 扰动协议、跟踪评估种子 101–110、扰动评估种子 101–120、M4 ckpt sha fc8f975b…8ceed9；tag `v1.0.0`。
- 文档：README 顶部「结项状态」、REPORT §0.1「结项口径」+ §7 重排、PLAN 历史条目逐条标注、ARTIFACT_INDEX 新节。
- 已关闭方向：观测扩维（D42）、数据侧（D48）、硬终止（D50）、奖励侧（D51–D53）、root 权重 1.5（D56）。唯一未测 = 终止线本身（REPORT §7 第 7 条），需单独预注册。
- 之后默认暂停，不再跑 GPU；新需求按「新增实验 + 先写判据」重新开。
