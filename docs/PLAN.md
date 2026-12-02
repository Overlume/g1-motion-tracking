# PLAN

按阶段推进；每个里程碑有明确验收标准，未达成不进入下一步。

## M0 阶段 0：核验与环境基线（完成 2026-11-11）

- [x] 硬件/WSL/GPU/软件只读核查
- [x] SuperMimic 身份、仓库、代码完整度、数据与许可核验
- [x] mjlab 基线能力与 G1 任务核验
- [x] 项目内隔离环境可 import mjlab / torch 可见 GPU
- [x] 最小 GPU 冒烟：环境创建 + 若干步 step，记录显存与耗时（runs/20261111-001-smoke）
- [x] 路线决定（用户授权智能体代选：mjlab 基线优先）
验收：`docs/STATE.md` 中"已完成"小节全部有证据；冒烟日志在 `runs/`。

## M1 阶段 1：G1 仿真与现成策略回放（完成 2026-11-12）

- [x] 跑通 `mjlab demo`（或等价 play）看到 G1 动作
- [x] 记录：显存峰值、num_envs、帧率、是否 CUDA graph 生效（runs/20261112-003-train-scale）
- [x] 明确区分：MuJoCo 运动学播放 vs 策略闭环驱动（回放走 checkpoint + 物理闭环；ghost 才参考姿态）
- [x] 量化评估脚本与 seed=0 基线（runs/20261112-001-eval：MPKPE 10.74 cm、R-MPKPE 3.42 cm、无跌倒）
验收：视频/截图 + `runs/` 记录 + 显存实测数字。

## M2 阶段 2：参考动作与转换

- [x] 选定动作来源：LAFAN1（先 dance1），后续 GMR 重定向；不用 BONES-SEED（D4）
- [x] LAFAN1 BVH -> GMR -> CSV -> mjlab npz 流水线打通（2026-11-13，`scripts/gmr_bvh_to_csv.py` + `scripts/csv_to_npz_local.py`）
- [x] 首个自制动作 `data/processed/fight1_s2_134s_20s.npz` 回放 + 量化评估（runs/20261113-001；2026-11-13 16:20 更正：runs/20261113-002 的 11.7 cm 作废，当时脚本忽略 dones，测的是 0.24 s 循环）
- [x] 跨 subject 一致性（LAB02：fight1_subject3；v2 重测见 runs/20261113-004，termination 开时 3 次 reset、10.58 s 之后的段不可用）
- [x] 评估协议 v2：1 env + 逐帧 done/reset 记录 + 分段 drift_rate + --ignore-terminations（runs/20261113-004~009）
- [ ] 校验补充项：脚底接触/穿地、重定向物理可行性
验收：转换前后对比图 + 转换日志 + 关节名逐项核对表。

## M3 阶段 3：训练理解与最小训练

- [x] 冒烟训练：512 env × 100 iter（runs/20261114-006，用户亲手，稳态中位 0.89 s、首次 11.84 s、显存峰值 505 MiB）
- [x] 证明参数确实更新（loss/策略变化）、检查点可回放（model_0→model_99 的 actor MLP 权重 mean|dw|≈7.3e-3；ckpt 已被 replay_policy 读回）
- [x] 用户亲手改一个有明确意义的参数，先预测后对比：2026-11-15 完成 LAB05（A/B 各 300 iter + 5 种子评估，`runs/20261115-002-m3b-eval`），三道预测命中 1/3；结论见该 run 的 README 与 D13
验收：训练曲线 + 检查点 + 用户练习记录（`docs/learning/`）。

## M4 阶段 4：武术类动作跟踪

- [ ] 选一个双足支撑、慢速、幅度适中的动作（如冲拳/太极起势）
- [ ] 训练到可完成，记录完成率/跟踪误差/摔倒率
验收：对比视频 + 指标表。

## M5 阶段 5：受控扰动

- [ ] 定义扰动协议（对象、坐标系、方向、大小、持续时间、动作阶段）
- [ ] 实现扰动注入（力/冲量，先小后大）
- [ ] 基线 vs 改进策略同条件对比，记录恢复时间与摔倒率
验收：协议文档 + 可重复脚本 + 表格。

## M6 阶段 6：复现总结

- [ ] 汇总所有 `runs/`，写复现报告与局限


### M3 训练侧改动清单（2026-11-13 拟定，每条都要同一套验收）

- [ ] 微调基线：从 scratch/model_49999.pt 出发，用 fight npz 做数百次迭代，记录 4096 env 的耗时/显存（已有 1.76-1.90 s/iter、1871 MiB）。
- [ ] 全局项：motion_global_root_pos 权重 0.5 -> 1.0、std 0.3 -> 0.15；对照 run 只改这一项。
- [ ] 观测补全局：把根相对世界的水平位置/朝向（或根速度）加入 policy 观测，解决看不见自己漂移的问题。
- [ ] 终止项补水平漂移：在 anchor_pos 系列里加水平分量，避免训练时静默漂移。
- [ ] 验收：同一片段（S3 + dance1）、同一 seed、同一评估脚本，对比 root_err_mean、drift_rate、R-MPKPE、摔倒次数。


### 取景与种子分布补充（2026-11-14）

- [x] 4 env 取景修复（`scripts/camera_fit.py` + `--camera fit`）：实测 4 台全部入镜（`outputs/videos/model_49999/960x540/cam_fit_final`）
- [x] S3 摔倒分布 N=5（`runs/20261114-001~005`）：5/5 摔倒，中位 11.66 s，范围 5.54–18.56 s
- [ ] 用户按原命令复验取景
- [x] LAB04：用户亲手起一次训练（512 env × 100 iter），先预测再实测 —— 2026-11-14 完成，runs/20261114-006（LAB04 文档与脚本已就绪：docs/learning/LAB04-smoke-train.md、scripts/lab04_smoke_train.sh；2026-11-14 用 64 env × 2 iter 自测脚本通过）
- [x] M3-b 微调对照（LAB05）：从 `scratch/model_49999.pt` 续训，单参数改动（global root pos 权重 0.5 -> 1.0、std 0.3 -> 0.15），同动作 S3、同 seed 0、各 300 iter，再各 5 种子评估。讲义 docs/learning/LAB05-ab-finetune.md，脚本 scripts/lab05_ab_finetune.sh（2026-11-14 就绪，自测通过）。**2026-11-15 完成**：两组 5/5 不摔、完成度 0.999，但 B root_err 43.34 -> 52.72 cm 更差


### 交接状态（2026-11-14 15:20）

- [x] 相机视角定稿（用户 15:19 确认"可用，不要再去改动"）：默认 follow / margin 1.3 / elevation -16 / azimuth 45 / min-distance 5.2
- [x] S3 五种子摔倒分布（5/5 摔倒，中位 11.66 s）
- [x] **已过**：LAB04 冒烟训练（2026-11-14，`runs/20261114-006`）→ M3-b 单参数对照（2026-11-15，`runs/20261115-002`）
- [x] **LAB06 只改 weight 的对照**（2026-11-16 完成，`runs/20261116-003`）：w1.5/std0.3 相对 w0.5/std0.3 的 root 误差 41.52 -> 25.72 cm（-38.1%，5 种子分布不重叠），R-MPKPE -2.4%、joint_rmse +0.5%，两组 0/5 摔；H1 成立、H2/H3 不成立（D15）。
- [x] **LAB07 权重扫描**（2026-11-16 完成，`runs/20261116-006-lab07-eval`）：root 41.52 / 30.86 / 25.72 / 22.95 cm（w0.5/1.0/1.5/2.5），相对上一档 -25.7% / -16.7% / -10.8%（单调下降、边际递减）；R-MPKPE 6.25 / 5.98 / 6.10 / 6.45（1.0 触底、2.5 出界）；四臂 0/5 摔。M4 定为 weight 1.5（D16）。
       - [x] **M4 规模训练**（2026-11-17 完成，`runs/20261117-001-m4-w15-finetune` + `runs/20261117-002-m4-eval`）：300 → 3000 iter 把 root xy 25.72 → 3.90 cm（−84.8%）、R-MPKPE 6.10 → 3.66、0/5 摔；H1 成立。**但泛化探针（`runs/20261117-003-generalization-probe`）显示换片段 0.3–2 s 即终止，属特化（D17）**
       - [x] **LAB09 泛化探针**（2026-11-17 完成，`runs/20261117-004-lab09-generalization`）：m4 train 0.999/3.88 cm vs held-out 0.101（2.02 s）vs S2 0.025；官方 train 0.333/82.83 cm、held-out 0.016 —— 3.90 cm 确认为 in-distribution 特化（D17）；终止开/关口径见 D18
       - [x] **M5 受控扰动**（2026-11-18 完成，`runs/20261117-005-m5-perturb`）：+y ≤0.90 m/s 崩、−x/−y 0.90–1.80、+x 1.80–3.60；未终止格后 0–1 s 13.2–54.4 cm（基线 3.88）；口径见 D19。2026-11-18 细化 +y（`runs/20261118-001-m5-threshold-refine`）：0.75 m/s 崩、0.90 m/s 终止，口径见 D20；2026-11-18 视频核对 4 例（`runs/20261118-002-m5-video-check`）确认终止格=跪坐倒地，`fall_detected` 只认平躺（D20 修订）；2026-11-18 零 GPU 姿态审计 80 次（`runs/20261118-003-posture-audit`）：39 跑完 / 10 姿态崩（全在 +y）/ 31 站立误差判罚（D21）
       - [x] **M6 报告与提交**（2026-11-18 完成）：`docs/REPORT.md`、`configs/perturb_protocol_v1.json`、`outputs/figures/`、README 结果表与结果图、`LICENSE` + `THIRD_PARTY_NOTICES.md`、8 次提交并已 push 到 Overlume/g1-motion-tracking（2026-11-18）
       - [x] **上传**（2026-11-18）：public 仓库 https://github.com/Overlume/g1-motion-tracking ，分支 `main`，作者 Overlume <overlume@qq.com>
- 完整交接：`docs/handoffs/HANDOFF.md`（**唯一**交接文档，**仅本地**，不入库；2026-11-20 合并旧交接后持续原地更新，D29）；当前事实以 `docs/STATE.md` + `docs/DECISIONS.md` 为准
- [x] **LAB11 姿态审计复现**（2026-11-18 完成）：用户 `scratch/lab11-repro/posture_audit.csv` 与 canonical 逐字节一致；80 次 rollout 三类 39/10/31，collapse 全在 +y；四道预测仅 Q1 的 survived 命中，判分见 `docs/learning/LAB11-prediction.md`
- [x] **LAB12 恢复实验**（2026-11-19 完成，`runs/20261119-001-lab12-recovery`）：6 格 × 5 种子 = 30 次，`--ignore-terminations` 跑推后 3 s → **2 稳 / 5 摔后恢复 / 23 倒地**（22 次 fall 命中）；31 次 upright_trip 里 74% 是延迟倒地。+x 600 N 2 稳 + 2 倒 + 1 临界，其余三方向 600 N 全倒；300 N 时 −x 4/5 恢复 vs −y 4/5 倒地 → “被判罚快”≠“站不住”（D22）。合并后 80 次扰动最终 46 没倒 / 33 倒。
- [x] **LAB13 冲量中点扫描 + LAB13b 真中间档补测**（2026-11-19，`runs/20261119-002-lab13-mid-impulse`、`runs/20261119-001-lab13b-true-mid`）：首轮实际 40/45 N·s（−x 全恢复、−y 倒 3/5）；补测 80/90 N·s（400/450 N）20 次全倒 → 六点 −x = 0/0/1/5/5/5、−y = 0/3/4/5/5/5（冲量 40/45/60/80/90/120），**单调**；5/5 从 80 N·s 起，边界夹在 60–80 N·s。单位口径与旧“非单调”更正见 D24。
- [x] **LAB14 重复实验测噪声底**（2026-11-19 完成，`runs/20261119-001-lab14-replicate`）：−y 60/80 N·s × 种子 101–105 × 3 遍 = 30 次；倒地数 4/4/4 与 5/5/5，倒地种子集合与唯一 transient 种子（102）三遍完全不变 → **判定层重跑噪声 = 0**；数值层有位级抖动（骨盆最低 ±1.1 cm、末尾 root ±3 cm、最长偏离 ±0.34 s）→ 20% 差别是种子抽样而非重跑噪声，要收紧只能加种子（D25）。用户预测判分 3.0/5（`docs/learning/LAB14-prediction.md`）
- [x] **LAB15 边界两格 20 种子**（2026-11-20 完成，`runs/20261120-001-lab15-boundary20`）：4 格 × 种子 101–120 = 80 次，39.8 min；60 N·s 时 −x 6/20（30%，12–54%）、−y **19/20**（95%，75–100%），Fisher p = 3.9e-5；80 N·s 两向 20/20（下界 0.83）。→ 两向边界不同（−x 过渡 60→80，−y 过渡 45→60），「5/5 从 80 起」作废（D26）；101–105 子集里 nx_j60 seed102 由 transient 翻成 down（D27）。用户预测判分 2.0/5
- [x] **LAB16 边界判定翻转率**（2026-11-20 完成，`runs/20261120-002-lab16-fliprate`）：`nx_j60` 三遍 6/6/5（翻转 4/20，20%）、`ny_j60` 19/18/18（1/20）；LAB15 的 6/20 修正为 5–6/20；区间端点 Fisher p = 1.0e-5 起，两向差异不撤（D28）。边界格此后默认 ≥3 遍
- [x] **LAB17 −y 过渡区**（2026-11-20 完成，`runs/20261120-003-lab17-y-transition`）：`ny_j45` 三遍 **11/11/12**（58%，CI 32–81%，翻转 3/20：102/109/115）、`ny_j50` **15/15/15**（75%，51–91%，0/20）→ −y 的 **50% 交点在 40–45 N·s 之间（插值 ≈44.3）**，过渡带改写为 40→50（D30）；过渡区中心翻转 3/20 高于 60 N·s 的 1/20 → 「边界格 ≥3 遍」扩到过渡区全部格。用户预测判分 2.2/5（`docs/learning/LAB17-prediction.md`）
- [x] **LAB18 −x 70 补点**（2026-11-21 完成，`runs/20261120-004-lab18-x70`）：`nx_j70` 三遍 **14/11/10**（中位 55%，遍包络 [27%,88%]，翻转 4/20；101–105 子集 5/5→3/5→3/5）→ **−x 的 50% 交点在 65–70 N·s 之间（中位插值 ≈68）**，与 −y 的 ≈44 相差 ≈23–24 N·s（D31）；4 个翻转全部是 rep1 down→后两遍 transient，记为首遍效应待验证。用户预测判分 2.5/5（`docs/learning/LAB18-prediction.md`）
- [x] **LAB19 四向对称性**（2026-11-21 完成，`runs/20261121-001-lab19-symmetry`）：+x/+y 的 60/80 各 20 种子 × 3 遍 = 240 次（2 h 4 min）。60 N·s：+x **0/20（20/20 stable）**、−x 5–6/20、−y 18–19/20、+y **20/20**；80 N·s：+x **0/20**（1 stable + 19 transient）、其余 20/20；四格翻转 0/20（合计 0/80）→ 边界顺序 **+y < −y < −x < +x**，「80 起全倒」对 +x 作废（D32）。用户预测判分 2.2/5
- [x] **LAB19b +x 100 N·s 补点**（2026-11-21 完成，`runs/20261121-002-lab19b-px100`）：`px_j100`（500 N）× 种子 101–120 × 3 遍 = 60 次（37 min 23 s）。三遍 k = **0/0/0**（0/20，CP [0%,16.8%]），stable 8/8/7、transient 12/12/13；二进制翻转 0/20、三分类翻转 **6/20**（全 S↔T）→ **+x 的 down 边界 >100 N·s，落在 100–120**（120 = 3/5，CI 14.7–94.7%；50% 交点只能写「约 110–120」）；stable 份额非单调（60 20/20 → 80 1/20 → 100 7–8/20）记观察（D33）

### 后续 LAB 路线（LAB17–LAB22，2026-11-20 拟定）

教学约定：一次只推进一个 lab；讲义写在 `docs/learning/LABxx-*.md`，用户亲手操作，智能体只写讲义、验收、纠错。

- [x] **LAB17 −y 过渡区**（2026-11-20 完成，`runs/20261120-003-lab17-y-transition`）：`ny_j45` 三遍 11/11/12（58%，[32%,81%]，翻转 3/20）、`ny_j50` 15/15/15（75%，[51%,91%]，0/20）→ **−y 的 50% 交点在 40–45 N·s 之间（线性插值 ≈44.3）**，D26 的「过渡 45→60」收窄为 40→50（D30）；LAB13 的「45 = 3/5」在 101–105 子集复现。讲义 `docs/learning/LAB17-y-transition.md`。
- [x] **LAB18 −x 70 补点**（2026-11-21 完成，`runs/20261120-004-lab18-x70`）：`nx_j70` 三遍 14/11/10（中位 55%，[27%,88%]，翻转 4/20）→ 交点在 65–70 N·s（中位插值 ≈68），与 −y 的 ≈44 相差 ≈23–24 N·s（D31）；4 个翻转全部是 rep1 down→后两遍 transient。原始设计：目标：−x 的过渡带从「60→80」两点变成 60/70/80 三点，估斜率与 50% 交点（两点插值 ≈66 N·s），并与 −y 的 ≈44 N·s 同口径对照；顺带检验「过渡区中心更不稳」是否也适用 −x。讲义 `docs/learning/LAB18-x70.md`、预测 `docs/learning/LAB18-prediction.md`（用户亲手跑，智能体只验收）。
- [x] **LAB19 方向对称性**（2026-11-21 完成，`runs/20261121-001-lab19-symmetry`）：四向 60/80 共 240 次，边界顺序 +y < −y < −x < +x，+x 在 80 仍 0/20（D32）。原始设计：`px_j60/px_j80`、`py_j60/py_j80` 各 20 种子 × 3 遍 = 240 次 ≈2 h。目标：把「−x 与 −y 边界不同」扩成四向对照，回答「推的方向 vs 推的大小」哪个主导。一次跑满 3 遍（用户 2026-11-21 要求，不探路）。讲义 `docs/learning/LAB19-symmetry.md`、预测 `docs/learning/LAB19-prediction.md`。
- [x] **LAB19b +x 100 N·s 补点**（2026-11-21 完成，`runs/20261121-002-lab19b-px100`）：补 `px_j100` 一格，60 次 37 min 23 s。结果：k = 0/0/0，+x 的 down 边界收窄到 **100–120**（>100），四向排序不变（D33）。原始设计：把 +x 的 down 边界从「80–120」缩成「80–100」或「100–120」，判断 +x 是陡转还是缓升；100 是唯一能把 80–120 对半切的点。讲义 `docs/learning/LAB19b-px100.md`、预测 `docs/learning/LAB19b-prediction.md`。
- [x] **LAB20 训练期 DR（2026-11-22 完成，负结果，D34）**：讲义 docs/learning/LAB20-dr.md + 预测 docs/learning/LAB20-prediction.md。已核实 mjlab tracking 默认就开着三项 startup DR（摩擦 0.3–1.2 / 质心 ±2.5,±5,±5 cm / 编码器 ±0.01 rad），所以本 lab = 把 DR 调强到 0.2–1.4 / ±4,±6,±6 / ±0.02，其余与 M4 一致。工具：scripts/lab20_dr_train.py（训练）、scripts/lab20_eval.sh + scripts/lab20_report.py（2 策略 × 3 窗口 × 10 种子）。预算 ≈ 2.7 h（smoke 5 min + 训练 1.9 h + 评估 40 min）。判据：heldout 是否提升、unseen 是否跟着提升、train 掉多少。  **实测：训练 1:35:01；train 0.999 / heldout 0.100 → 0.018（10/10 更差）/ unseen 0.025 → 0.024。判分 1.9/5。**
- [x] **LAB20b 加强 DR ckpt 的抗推对比（2026-11-22 完成，`runs/20261122-001-lab20b-perturb`，D35）**：把 LAB12 协议（60 N·s 两向 × 20 种子 101–120 × 3 遍 = 120 次，**1 h 13 min 31 s**）搬到 LAB20 的 `model_52998.pt`（sha e3747012…25b287），只换 ckpt。实测：**-x 三遍 k = 0/0/0**（M4 6/20；翻转 0/20；Fisher p = 0.0202；6 个失败种子全部转站住）；**-y 三遍 k = 20/19/20**（M4 19/20；翻转 1/20；p = 1；seed102 系统性变差）。机制：-x 的 20/20 全是 transient、骨盆从未触地（最低 0.447–0.466 m），但末尾 root 误差中位 92.9 cm（M4 非倒地 18.7 cm）→ DR 的收益是「退让式不倒」，不是「不丢跟踪」，且只在 -x 有效（D35）。工具 `scripts/lab20b_perturb.sh` / `scripts/lab20b_compare.py`；讲义 `docs/learning/LAB20b-robust.md`、预测判分 2.5/8 ≈ 1.6/5。
- [x] **LAB21 观测加世界系根位置/速度（2026-11-25 完成，runs/20261125-003-lab21-world-obs，D42）**：只改 actor 观测——末尾追加 root_pos_w（机器人根世界坐标，scale 0.5、噪声 ±0.1 m）与 root_vel_w（世界系线速度，scale 0.5、噪声 ±0.1 m/s），actor 160 → 166 维；critic / 奖励 / 终止 / DR / 超参 / 迭代数 / 种子全同 M4。训练：热启动 model_49999.pt（旧格式 ckpt 自动迁移并按 160→166 扩展第一层与优化器动量）、3000 iter / 4096 envs、目标终点 52998，**可中断续训**（重跑同一条命令）。评估：3 窗口（S3 0 s / S3 120 s / S2 134 s）× 10 种子（101–110）= 30 次，基线直接用 LAB20 已跑好的 M4（`runs/20261121-003-lab20-dr/eval/m4`），不重跑。判据（先定）：held-out 完成度 Δ ≥ +0.05 且 ≥7/10 同向、train 不掉 = **A 有效**；held-out 涨但 unseen 不动 = **B 只换记忆方式**；|Δ| < 0.01 或变差 = **C 假设被否**。成本：训练 ≈1 h 35 + 评估 ≈20 min ≈ **2 h**。工具 `scripts/obs_world.py`（观测项定义，训练/评估共用）、`scripts/lab21_obs_train.py`（训练+续训）、`scripts/lab21_eval.sh`（评估+出表）、`scripts/lab21_report.py`（配对表+图）、`scripts/lab21_push.sh`；`scripts/eval_tracking.py` 新增 `--obs-world-root` 开关（默认行为不变）。讲义 `docs/learning/LAB21-world-root-obs.md`、预测 `LAB21-prediction.md`。**实测：训练 1 h 44、评估 18.8 min；train 0.999 / held-out 0.100 → 0.018（存活 1.98 s → 0.34 s，61 次 ee_body_pos 终止、非摔倒）/ unseen 0.025 → 0.038（误差变差）；判分 4.5/8 ≈ 2.8/5。机制：位置三维权重范数 0.12/0.12/0.22（老维度中位 1.68）、速度 1.14/0.92/1.47；新维度归一化 std 4.50（数据 0.31/0.58），count 继承 5.21e9。**
- [x] **A1 判定口径审计（2026-11-22 完成，`runs/20261122-002-transient-audit`，D36）**：把已有 recovery.json 回算「偏离时长 + 末尾 root 误差」，把 transient 分擦边型/退让型。实测：+x 80 的 57 次 transient 全是擦边（偏离 0.2 s、root 4.5 cm）→ D32 维持；DR 的 −x 60 是 **60/60 全退让**（root 93.4 cm vs M4 18.2 cm）→ D35 补量化；+x 100 为中间态（20.7 cm）。工具 `scripts/lab_transient_audit.py` + `scripts/lab_transient_audit_plot.py`。
- [x] **LAB22 参考动作脚底接触/穿地校验（2026-11-25 完成，runs/20261125-002-lab22-foot-contact，D41）**：M2 遗留（PLAN M2 未勾项）。用 G1 MJCF 对 4 段 npz 逐帧 FK（脚底 7 块碰撞 box 的最低角点 z），输出穿地深度（max/p99）、接触比例（任一足/双足/腾空）、最长悬空、骨盆高度；Part B 用已有 metrics.csv 的 pelvis_z 与 ref_pelvis_z 算策略骨盆 offset。判据：穿地 max ≤20 mm 且 p99 ≤20 mm = OK、20–50 = WARN、>50 = FAIL。成本：CPU ≈82 s + <1 s，零 GPU。工具 `scripts/lab22_foot_audit.py` + `scripts/lab22_policy_offset.py`；讲义 `docs/learning/LAB22-foot-contact.md`、预测 `LAB22-prediction.md`。**实测**：4 段里 3 段 FAIL——s3_000s（训练）**59.6 mm**（p99 38.6、>20 mm 帧 46/999、接触仅 **34%**、双足 13%、最长悬空 **3.82 s**、脚底 p50 **+2.8 cm**）、s2_134s 59.0 mm、dance1 53.3 mm（但接触 90%、p50 +0.8 cm）；只有 held-out 段 s3_120s 合格（16.7 mm）。Part B：M4 骨盆比参考**低 1.70–1.76 cm**（均值 −1.62，|Δ|>2 cm 占 47–48%）→ 策略「往下够地面」而非悬空。判分 1.5/8 ≈ 0.9/5。结论：root 误差 3.90 cm 含 ≥1.6 cm 参考不可行成分，完成度 0.999 只能读作「没摔、跑完」（D41）。
- [x] **LAB23 DR 单档消融（2026-11-23 完成）**：把 LAB20 的三档加强拆成三个单因素臂（`fric` 摩擦 0.2–1.4 / `com` 质心 ±4/6/6 cm / `bias` 编码器 ±0.02 rad，其余两项回默认），训练口径同 M4/LAB20（热启动 model_49999、3000 iter、4096 envs、seed 0）。评估按 D35/D36 的三数口径：nx_j60 × 20 种子 × 3 遍 + ny_j60 × 1 遍 + held-out S3 120 s × 10 种子。工具 `scripts/lab23_ablate.sh`（run/report/show，可中断续跑）+ `scripts/lab23_report.py`。成本：3 臂 ≈7 h 30 min（训练 4 h 45 + 扰动 2 h 27 + held-out 21 min）；两臂版 ≈5 h。讲义 `docs/learning/LAB23-dr-ablation.md`、预测 `LAB23-prediction.md`。目标：回答「哪一档造成 held-out 崩塌」「哪一档换来退让式不倒地」。
- [x] **LAB24 摩擦档强度扫描（2026-11-24，D38）**：只沿摩擦一档加深——f14 = 0.2–1.4（复用 LAB23 fric ckpt，不重训）、f20 = 0.2–2.0、f30 = 0.2–3.0；com/bias 回 mjlab 默认。训练口径同 M4/LAB20/LAB23；评估 nx_j60 × 20 种子 × 3 遍。**实测（runs/20261123-001-lab24-fric-scan）：非单调——f14 2/2/1（5/60，8%）、f20 10/14/15（39/60，65%）、f30 0/0/0（0/60）**；非倒地 root 中位 f14 82.3 / f20 68.7 / f30 **18.7 cm**（≈M4 18.2，p75 38.6、max 61.8）→ 只有 3.0 档同时满足 D37 判据，但仍 21/60 漂 ≥30 cm、单 seed 三遍极差 49.5 cm。f14 复跑 5/60 vs LAB23 6/60 = 又一次 D28 翻转（seed119）；f20 逐遍 10→14→15 → 过渡区 3 遍不够。工具 `scripts/lab24_fric_scan.sh`（含断点续训，f30 实跑中用过）+ `scripts/lab24_report.py`；讲义 `docs/learning/LAB24-fric-scan.md`、预测 `LAB24-prediction.md`（判分 2.5/8）。见 REPORT §2.5.16、D38。
- [x] **LAB25 摩擦上界收敛（2026-11-24 实测，D39）**：回答 D38 的两个未定项——(a) f20（0.2–2.0）的 65% 是否复现（重训训练 seed 1）；(b) f30（0.2–3.0）是否也改 −y（复用 LAB24 ckpt 测 ny_j60 / ny_j45，零训练）。四臂：f30ny60 / f30ny45（eval-only）+ f20s1 / f30s1（训练 seed 1，3000 iter、4096 envs、热启动 model_49999）→ nx_j60 × 20 种子 × 3 遍 = 240 次评估。工具 `scripts/lab25_dr_seed.sh`（run/train/eval/report/status，可断点续训；f30 ckpt 用 sha 1119f986…455ba0 校验）+ `scripts/lab25_report.py`（跨训练 seed 表 + −y 表 + 双面板图）。判定线：f20 seed1 每遍 ≥9/20 = 同向、≤4/20 = seed0 孤立；f30 seed1 ≤2/20 且 root 中位 ≤40 = 复现；ny_j60 ≤10/20 = 也改了 −y。成本 ≈5 h 50（训练 3 h 20 + 评估 2 h 25）。讲义 `docs/learning/LAB25-converge.md`、预测 `LAB25-prediction.md`。
  **实测**（`runs/20261124-001-lab25-converge`）：f20 seed1 **5/5/4**（14/60，23%，p=1.0 vs M4；root 71.4、非倒地全漂移）
  → 65% 属 seed0 离群；f30 seed1 **1/3/3**（7/60，12%，p=0.09–0.70）→ 0/60 只部分复现；f30 的 −y：ny_j60 **20/20/20**、
  ny_j45 **0/0/0**（M4 34/60，p<1.5e-4；49/60 退让、root 87.2）→ 「−y 无收益」只在 60 N·s 饱和点成立。
  实测（`runs/20261122-003-lab23-dr-ablation`，三臂训练 1 h 40–41 min/臂、评估 230 次 ≈2 h 15 min）：nx_j60 逐遍 fric **2/2/2**（10%，池化 p=0.019）、com 13/15/15（72%）、bias 19/19/19（95%），M4 6/6/5、LAB20 0/0/0；fric 的 54/54 非倒地全是**漂移型**（root 中位 81.2 cm）、com 17/17 漂移、bias 2 漂移 1 退让；三臂 held-out **全 0.018** → 崩塌与档位无关（D37）。下一步：摩擦档强度扫描。

- [x] **LAB26 −y 50/55 N·s 补点（2026-11-25 完成，D40）**：补齐 f30（摩擦 0.2–3.0，复用 LAB24 ckpt sha 1119f986…455ba0）在 −y 的过渡区——ny_j50（0,−250,0）与 ny_j55（0,−275,0），20 种子 101–120 × 3 遍 = 120 次 ≈1 h 10，零训练。目标：把 LAB25 的端点（45 = 0/60、60 = 60/60）变成 4 点曲线，定位 3.0 档的 −y 50% 交点并给出非倒地跟踪代价（root 中位 / 退让占比）。工具 `scripts/lab26_ymid.sh`（run/report/status/show，可断点续跑，启动校验 ckpt sha）+ `scripts/lab26_report.py`（表 1 曲线与交点插值、表 2 root/退让/漂移、逐遍 Fisher）。讲义 `docs/learning/LAB26-y-f30-mid.md`、预测 `docs/learning/LAB26-prediction.md`（本次未作答，直接给参考回答）。  **实测（runs/20261125-001-lab26-y-f30-mid，63.0 min）：ny_j50 5/5/4（14/60，23%，CP 13.4–36.0%，vs M4 75% p=0.0039/0.0039/0.0012）、ny_j55 20/19/19（58/60，97%，CP 88.5–99.6%）→ 交点 M4 ≈44.4 → f30 ≈51.8（+7.4 N·s）**；非倒地 root 中位 87.2 / 110.8 / 120.8 cm（45/50/55），退让占比 82% → 100%；ny_j50 翻转 5/20、ny_j55 1/20。→ 3.0 档是「延迟 7 N·s」而非「抬高天花板」（55 已 97%、60 仍 100%）。见 D40。

- [x] **LAB27 多片段联合训练（2026-11-25 讲义与工具就绪，2026-11-26 实测完成，D43；`docs/learning/LAB27-multiclip.md`）**：训练从 1 段变 2 段——S3 0–20 s（原样）+ dance1 0–20 s（新片段，先做地面高度校正过 D41 闸），其余与 M4 完全一致（热启动 model_49999、3000 iter、4096 envs、seed 0、目标 52998、DR 默认、160 维观测），回答「单片段训练是不是 held-out 0.100 的成因」。三步：Part A `scripts/lab27_ground_fix.py` 对 dance1 的 0–20 s 与 60–80 s 做「接触帧地面钳制 + 腾空帧线性插值」（实测 before 32.9/9.9 mm → after 3.5/5.9 mm，p99 0.8/2.5 mm，闸门 PASS）；Part B `scripts/lab27_multiclip_train.py` 把两段打成 packed 目录（motion_ends = [999 1999]，因为 mjlab 启动校验只接受单个存在路径，list 会被 ValueError 拦下）再训练 ≈1 h 45，支持中断续训；Part C `scripts/lab27_eval.sh` + `scripts/lab27_report.py` 跑 4 窗口（train S3 0 s / heldout S3 120 s / unseen S2 134 s / dance dance1 60–80 s）× 10 种子 × 2 策略 = 80 次 ≈50 min。判据：(A) held-out ≥0.15 且 ≥7/10 同向 → 数据是瓶颈之一；(B) 只涨训练片段 → 只会多记一段；(C) held-out <0.05 → 异质片段损害专精。预测 `docs/learning/LAB27-prediction.md`。成本 ≈2 h 40。
  **实测**（runs/20261125-004-lab27-multiclip，训练 1 h 43 min 47 s、评估 80 次 ≈50 min）：train 0.999 → 0.999（但 MPKPE 5.65 → **7.51 cm**、root 3.86 → **6.04 cm**）；held-out 0.099 → **0.097**（Δ −0.003，10/10 平）；unseen 0.025 → **0.026**；dance1 60–80 s 0.061 → **0.108**（Δ +0.046，9/10 更好）→ **属 (B) 只涨训练动作家族**，代价是训练片段精度。地面校正 32.9/9.9 → 3.5/5.9 mm 均过闸。下一步 LAB28（同动作距离曲线）。
- [x] **LAB28 窗口距离曲线（2026-11-26 讲义与工具就绪，2026-11-27 实测完成，D44）**：零训练，只换被评估的动作窗口——dance1 的 0/20/40/60/80/100 s 各 20 s（6 段互不重叠，必须含 0 s 作为「距离 0」上限锚点；4 段新生成都要过 D41 闸 max ≤20 mm 且 p99 ≤20 mm），用 M4 与 LAB27 两个 ckpt × 10 种子（101–110）= 120 次 ≈75 min，回答「记忆的作用半径」：完成度随「距训练窗口的时间距离」怎么衰减。判据：(A) 单调衰减且远端收敛到 M4 水平 → 有半径（加数据要沿时间铺满）；(B) 只有 0 s 高、20 s 就掉到 M4 → 纯局部记忆（改方法，别再加段）；(C) 平台/不单调 → 距离不是主因（先查参考/相位）。工具 `scripts/lab28_window_curve.sh`（build/run/report/show；按 summary.json 跳过、拒绝 RUN=runs、校验 LAB27 ckpt sha 8745f96e…125dac）+ `scripts/lab28_report.py`（两张表 + 逐种子配对 + 自动描述曲线形状 + 双面板图）。讲义 `docs/learning/LAB28-window-curve.md`、预测 `docs/learning/LAB28-prediction.md`。成本 ≈80 min。
  **实测**（runs/20261126-001-lab28-window-curve，零训练 120 次，1 h 15 min 40 s）：完成度 M4 → LAB27 = 0 s 0.484 → **0.999**（+0.515，10/0/0）、20 s 0.070 → **0.244**（+0.174，10/0/0）、40 s 0.115 → **0.055**（**−0.060**，0/10/0）、60 s 0.061 → 0.108（+0.046，9/0/1）、80 s 0.191 → **0.309**（+0.118，10/0/0）、100 s 0.064 → 0.101（+0.037，10/0/0）；**曲线非单调（属 (C)）**→ 记忆没有可测的时间半径（距离 vs Δ 的 ρ = −0.600，p=0.21）；完成度被窗口难度污染（M4 基线 0.061–0.484，0 s 窗最慢 4.01 rad/s）；首段对齐 MPKPE 10.5→3.5 / 15.4→4.0 / 13.9→14.5 / 17.8→15.4 / 35.0→11.7 / 11.2→10.3；内容新颖度 vs Δ 的 ρ = −0.886（p=0.019，n=6 探索性）→ 下一步「全段覆盖训练」（LAB29）。

- [x] **LAB29 全段覆盖训练（2026-11-27 讲义与工具就绪，2026-11-29 实测完成，D45；`docs/learning/LAB29-coverage.md`）**：检验「记忆的增益是内容相似」是不是因果——把 dance1 六段（0/20/40/60/80/100 s，各 1000 帧）+ fight1 S3 0–20 s（999 帧）**全部**打成 packed 目录（motion_ends = [999 1999 2999 3999 4999 5999 6999]）再训练 3000 iter（4096 envs、seed 0、热启动 model_49999、目标 52998），其余与 M4 完全一致；评估 9 窗口（train / heldout / unseen + dance1 六窗口）× 10 种子 = 90 次，M4 与 LAB27 的数字直接复用（LAB28 run + LAB27 run，同协议同种子）。判据先定死：六窗口里 Δ（LAB29 − LAB27）≥ +0.02 的 ≥5 个 → (A) 覆盖有效；≤2 个 → (B') 局部提升；其余 → (C) 部分覆盖；另外单看 train 掉没掉（>0.1 = 容量被摊薄）。工具 `scripts/lab29_cover.sh`（build/train/eval/report/show，train 可中断续训、eval 按 summary.json 跳过、拒绝 RUN=runs）+ `scripts/lab29_report.py`（三策略 9 窗口表 + 逐种子配对 + 新颖度相关 + 双面板图）。预测 `docs/learning/LAB29-prediction.md`。成本 ≈2 h 50（训练 ≈1 h 50 + 评估 ≈56 min + 出表 <1 min）。
  **实测**（runs/20261127-001-lab29-cover，训练 1 h 36 min 15 s、评估 90 次 56 min 12 s）：motion_ends [999 1999 2999 3999 4999 5999 6999] 校验通过；dance1 六窗口完成度全 **0.999**（**in-sample**，六窗口即训练数据）、train 0.999 不变、heldout 0.099/0.097 → **0.094**、unseen 0.025/0.026 → **0.065**（10/10）；精度：train MPKPE 5.65 → 7.51 → **17.75 cm**、root 3.86 → 6.04 → **16.49 cm**，六窗口 MPKPE 7.1–9.8 cm。→ 预注册判据 (A) 达成但属记忆上限；**同动作未见窗口无迁移**，跨动作只多撑 40 帧且更飘。判据设计缺陷记入 D45 决定 2。下一步 LAB30（**留两窗训练**：丢掉 dance1 40–60 / 80–100 s，检验覆盖率能否外溢）。
- [x] **LAB30 留两窗训练（2026-11-29 讲义与工具就绪，同日实测完成，D46；`docs/learning/LAB30-loo.md`）**：LAB29 的六个 0.999 属 in-sample（D45 决定 2），本 lab 改成「训练时故意不练两个窗口」——训练 5 段 = fight1 S3 0–20 s + dance1 0/20/60/100 s（**丢掉 40–60 与 80–100**，两窗都夹在训练窗中间、两侧都有邻居），3000 iter / 4096 envs / seed 0 / 热启动 model_49999 / 终点 52998，其余与 M4 完全一致；评估 9 窗口（train / heldout / unseen + dance1 六窗）× 10 种子 = 90 次，M4 与 LAB27 复用 LAB28 / LAB27 的历史数字（同协议同种子）。判据先定死：两个留出窗都比「M4 与 LAB27 里较好的那个」高 ≥ +0.02 → (A) 覆盖可外溢；都低于 → (B) 窗口级记忆；一高一低 → (C) 部分外溢。护栏：四个训练窗必须 ≥0.95，否则训练有问题、结论作废。工具 `scripts/lab30_loo.sh`（build/train/eval/report/show，train 可中断续训、eval 按 summary.json 跳过、拒绝 RUN=runs、评估前校验 ckpt iter ≥ 52998）+ `scripts/lab30_report.py`（三策略 9 窗口表 + 留出窗逐种子配对 + 精度列 + 判据判定 + 双面板图）。预测 `docs/learning/LAB30-prediction.md`。成本 ≈2 h 40（训练 ≈1 h 36 + 评估 ≈1 h）。
  **实测**（runs/20261129-001-lab30-loo，训练 1 h 32 min 17 s、评估 90 次 55 min 28 s）：motion_ends [999 1999 2999 3999 4999] 校验通过（片段名无 040/080）；留出窗完成度 **0.999 / 0.999**（10/10，Δ +0.884 / +0.690）、四个训练窗自检 0.999；但留出窗 MPKPE **20.8 / 21.1 cm**（训练窗 6.4–9.4，2.5×）、root 19.8 / 20.1；同视界（前 49 / 190 帧）8.5 / 9.5 好于 LAB27 13.5 / 29.5 与 M4 13.5 / 33.5；终止判据 anchor_pos / ee_body_pos 只约束 z ±0.25 m → 完成度对水平漂移不敏感。fight1：train 0.999、heldout 0.092、unseen **0.124**（LAB29 0.065，只作观察）。→ 判据 (A) 但机制未分离（片段数 2→5 与邻接同时变），下一步 LAB31 near vs far。
- [x] **LAB31 near vs far 等数量对照（2026-11-29 讲义与工具就绪，2026-11-30 实测完成，D47；docs/learning/LAB31-nearfar.md）**：LAB30 判据 (A) 达成但**机制未分离**——LAB27（2 段）→ LAB30（5 段）同时改了片段数（2→5）与邻接（新增 20–40、60–80 正是被留出窗 40–60 s 的邻居），所以「内容相似带来外溢」不能写（D46 决定 2）。本 lab **固定片段数 = 3，只改距离**：near = fight1 S3 0–20 s + dance1 **20–40 s + 60–80 s**（两侧紧贴 w040）；far = fight1 + dance1 **0–20 s + 100–120 s**（距离 20 s / 40 s）；两臂都**不训** w040，3000 iter / 4096 envs / seed 0 / 热启动 model_49999 / 终点 iter 52998，其余与 M4 完全一致（期望 motion_ends [999 1999 2999]）。评估每臂 25 次（w040 × 10 种子 + 该臂两个训练窗 × 5 + fight1 held-out × 5）= 50 次；M4 / LAB27 / LAB30 的 w040 数字复用 LAB28 / LAB30 历史（同协议同种子）。判据先定死：near ≥0.95 且 far ≤0.60 且 Δ ≥ +0.20 → **(N) 邻接成立**；两臂都 ≥0.95 且 |Δ|<0.10 → **(F) 片段数/多样性**；两臂都 <0.60 → **(X) 3 段不够**；其余 **(M)**；护栏 = 两臂在各自训练窗上 ≥0.95。工具 `scripts/lab31_nearfar.sh`（build/train/eval/report/status；训练可中断续训、eval 按 summary.json 跳过、拒绝 RUN=runs、评估前校验 ckpt iter ≥ 52998）+ `scripts/lab31_report.py`（5 行主探针表 + 自检门 + (N)/(F)/(X)/(M) 判定 + 精度 + 双面板图）。讲义 `docs/learning/LAB31-nearfar.md`、预测 `docs/learning/LAB31-prediction.md`。成本 ≈3 h 15–35（训练 2 × ≈1 h 25 + 评估 ≈31 min）。
  **实测**（runs/20261129-002-lab31-nearfar，训练两臂各 ≈1 h 33（合计 3 h 06）、评估 50 次 ≈30 min、总 ≈3 h 38）：near w040 **0.999**（10/10）、far **0.999**（10/10），Δ = **0.000**、CP 95% 下界 0.6915；自检门 PASS（四段训练窗全 0.999）；w040 MPKPE **19.1 / 20.9 cm**、root 17.9 / 20.2（自检窗 6.6–11.6 → 2–3 倍），前 200 帧 14.9 / 15.2；held-out fight1 near 0.071（15 帧）/ far 0.109（104 帧），同视界 MPKPE 7.0 / 5.9（只作观察）。→ 判据 **(F) 片段数/多样性**：3 段就够、邻接无关；LAB27 的 2 段 0.054 → far 3 段 0.999（多出的那段离 w040 40 s）→ **2 → 3 段是阈值**；LAB28 的 ρ = −0.886 与片段数混淆，降级为探索性。下一步 LAB32（2 段 × 40 s vs 3 段 × 20 s，分离帧数与段数）。
- [x] **LAB32 2 段 / 2999 帧 vs 3 段 / 2999 帧：分离「帧数」与「段数」（2026-11-30 讲义与工具就绪，2026-11-30 实测完成，D48；`docs/learning/LAB32-twoseg.md`，D47 决定 3）**：LAB31 留了一个混淆——LAB27 的 2 段只有 1999 帧、3 段是 2999 帧，「2 段不够」可能是段数不够，也可能是帧数不够。本 lab 只训一个臂 **two** = fight1 S3 0–20 s（999 帧）+ dance1 80–120 s（2000 帧连续 40 s）= **2999 帧 / 2 段**，帧数与 LAB31 完全相同、只改段数；dance 段选 80–120 s 是因为参考关节速度 11.69 / 11.84 rad/s 最接近主探针 w040（13.05，LAB28 审计），且离探针 20 s 不是邻居（0–40 s 只有 4.01 / 8.29）。主探针仍是 dance1 40–60 s（w040，10 种子 101–110）；自检 = 本臂两段 dance1 80–120 s 与 fight1 0–20 s（各 5 种子）；旁证 = fight1 S3 120–140 s（5 种子，只观察）。判据先定：w040 ≥ 0.95 → **(T) 帧数是阈值（约 3000 帧）**；≤ 0.60 → **(S) 3000 帧必须至少 3 段**；0.60–0.95 → **(M)**；自检窗 < 0.95 → **(X) 无效**。工具 `scripts/lab32_twoseg.sh`（build/train/eval/report/status；可中断续训、按 summary.json 跳过、拒绝 RUN=runs、评估前校验 ckpt iter ≥ 52998）+ `scripts/lab32_report.py`（主探针表 + 自检门 + (T)/(S)/(M)/(X) + 精度与同视界 + 双面板图）；预测 `docs/learning/LAB32-prediction.md`。成本 ≈1 h 50（训练 ≈1 h 33 + 评估 25 次 ≈18–22 min）。冒烟证据（产物已删）：dance1 80–120 s 过 D41 闸 **max 6.3 mm / p99 2.5 mm**（2000 帧）、3 iter / 64 envs 训练通过、`motion_ends = [999 2999]` 合计 2999 帧、合成树出表出图与 (T) 判定通过。

  **实测**（runs/20261130-001-lab32-twoseg，训练 2 h 40 min 15 s、评估 25 次 18 min 37 s、总 ≈3 h 05）：motion_ends [999 2999] 校验通过（999 + 2000 = 2999 帧 / 2 段）；主探针 w040 完成度 **0.302**（10/10，0.302–0.303，k = 0/10，CP 95% 下界 0.000），Δ（two − 3 段均值）= **−0.697**，同样 2999 帧的 near / far 都是 0.999 → 判据 **(S) 段数不够**；自检 dance1 80–120 s **1.000**、fight1 0–20 s **0.999**（各 5/5）→ 自检门 PASS；held-out fight1 120–140 s **0.100**（92 帧）≈ M4（0.099）；精度 w040 MPKPE **17.2 cm**、root 16.5（仅活 302 帧），前 200 帧 16.5 / 16.1 比 near 14.9 / far 15.2 还差 → 「两段也不准」；失效形态是 `ee_body_pos` 在 6.04 s 终止（301/603/904 步 reset），不是摔倒。→ D48：阈值是「至少 3 段」不是总帧数；数据侧关门。

- [x] **LAB33 误差预算完成度（QC / TTFB）：给「完成度饱和」造一把不饱和的尺子（2026-11-30 讲义与工具就绪，2026-11-30 实测完成，D49；`docs/learning/LAB33-quality.md`，D48 决定 3「转方法侧」）**：零训练、零 GPU，只读已有 rollout 的逐帧 `metrics.csv`，对 M4 / LAB27 / near / far / LAB30 / two（w040 × 种子 101–110）重算 **QC@X**（20 s 内 MPKPE 与 root 同时 ≤ X 的步数 / 1000，终止后的步不计）与 **TTFB@X**（首次越界时间）；X 默认 20 cm，另报 15 / 25 只作趋势。护栏 = 两个 in-sample 自检窗（two@s80_120、near@w020）QC@20 ≥ 0.95；预注册判据：(A) near/far 都 ≥ 0.90、(B) 0.60–0.90、(C) 任一 < 0.60、(X) 自检不过。工具 `scripts/lab33_quality.py` + `scripts/lab33_run.sh`（analyze/status/show，默认 `RUN=runs/20261130-002-lab33-quality`）。成本 <5 min。判分后：若 (B)/(C)，下一枪 LAB34 = 训练期「误差预算终止」（mpkpe 或 root > 20 cm 连续 0.5 s 终止），数据同 LAB31 far；若 (A)，转奖励侧。

  **实测**（runs/20261130-002-lab33-quality，零训练 <5 min）：判定 **(C)** —— near QC@20 **0.589**（逐种子 0.53–0.64）、far **0.491**（0.44–0.53），两臂完成度都是 0.999；LAB30（5 段）0.605、two 0.177、M4 0.036、LAB27 0.033；自检门 PASS（two@dance1 80–120 s 0.999、near@dance1 20–40 s 0.998，全程未越界）；TTFB@20 中位 1.7–2.2 s → 首次越界后反复穿越 20 cm 带，不是单向慢漂；near/far 完成度 Δ = 0.000 而 QC@20 Δ = +0.098（10/10，单训练 seed 只作观察）。→ 主尺改为 QC@20 + TTFB@20（D49）；下一枪 LAB34（训练期误差预算终止）。


- [x] **LAB34 训练期误差预算终止：把「别被 z 终止」换成「别出 20 cm 预算」（2026-11-30 登记，2026-11-30 讲义与工具就绪，2026-12-01 实测完成，判定 (X)；D49 决定 4、D50；口诀/算法与判据见 `docs/learning/LAB34-budget-term.md`）**：LAB33 证明完成度 0.999 的 3 段臂只有 49–61% 的步数同时在两个 20 cm 内，根因是训练期终止只看 z ±0.25 m，与「跟得准」解耦。本 lab 在 M4 原终止之外加一条：`mpkpe > 20 cm` **或** `root_err > 20 cm` **连续 0.5 s**（25 步 @50 fps）即终止；数据同 LAB31 far（fight1 S3 0–20 s + dance1 0–20 + 100–120 s，3 段 / 2999 帧），单臂、其余同 M4（3000 iter × 4096 envs × seed 0、热启动 model_49999、终点 52998）。评估同 LAB33：w040 × 10 种子 + far 两个训练窗 × 5 + fight1 held-out × 5（25 次），主指标 QC@20 + TTFB@20 + 完成度 + MPKPE/root。判据先写死：**(A)** QC@20 ≥ 0.75 且完成度 ≥ 0.90 → 修终止有效；**(B)** QC 0.60–0.75 或完成度 0.60–0.90 → 部分有效/付代价；**(C)** QC ≤ 0.60 → 终止不够，下一枪动奖励；**(X)** 自检 QC@20 < 0.95 或完成度 < 0.30 → 终止过狠，作为单因素改 1.0 s 或 30 cm 重跑并记录。基线 = far 的 QC@20 **0.491** / 完成度 0.999。成本 ≈2 h（训练 ≈1 h 33 + 评估 25 次 ≈20 min）。

  **讲义与工具就绪（2026-11-30）**：`scripts/lab34_budget.sh`（build/train/eval/audit/report/status；train 自动 tee `$RUN/train.log`）、`scripts/lab34_budget_train.py` + `scripts/lab34_budget_term.py`（连续 25 步越界、启动豁免 25 步、time_out=False）、`scripts/lab34_probe.py`（128 envs 零动作 30 步：第 2 步 mpkpe 6.7 cm / root 4.5 cm，第 25 步 mpkpe 19.4 cm → RSI 噪声到不了 20 cm，豁免取 25 步）、`scripts/lab34_audit_terms.py`（训练等价环境数终止项，诊断不判分）、`scripts/lab34_report.py`（QC@15/20/25 + TTFB + 完成度 + MPKPE/root + 虚拟预算终止 + far 逐种子配对 + 图）；讲义 §0–§8、预测题 5 题 8 分。参数用 100 iter × 4096 envs pilot 确认不荒谬（第 33 iter episode 57–76 步，far 前 8 iter 20→78 步，同量级），pilot 产物已删。成本 ≈2 h。
  **实测**（runs/20261201-001-lab34-budget，训练 1:33:40）：判定 **(X)** —— w040 QC@20 **0.055**（对照组 far 0.491，配对 Δ −0.436、0/10 为正）、完成度 0.166；训练窗 w000 **0.999 / QC@20 0.924**、w100 **0.109 / 0.031** → 自检门不过；训练 episode 167 步 vs far 318 步、error_budget 占训练终止 49%；w100 上基线 far 自己就有 14.3% 步数越界（w000 为 0）→ 终止项把快片段砍到 1–2 s，策略只学会「不会被砍的那一段」；离线虚拟屏显示 30 cm / 1.0 s 仍把 w040 砍到 5.2 s → 硬终止线关门（D50）。
- [x] **LAB35 奖励侧精度（把主尺写进奖励）：r = −mpkpe_cm/20（权重 1.0）**（2026-12-01 登记、2026-12-01 讲义与工具就绪，2026-12-01 实测完成，判定 (X)；D50 决定 3、D51）：单臂、数据 / 3000 iter / 4096 envs / seed 0 / 热启动 / 评估 25 次逐项同 LAB31 far，唯一新增 = 奖励项 `motion_mpkpe_l1`；判据 (A) QC@20 ≥ 0.75 且完成度 ≥ 0.90、(B) 0.60–0.75 或 0.60–0.90、(C) ≤ 0.60、(X) 自检 < 0.95 或完成度 < 0.30；基线 far QC@20 0.491、完成度 0.999；成本 ≈2 h。
  **讲义与工具就绪（2026-12-01）**：`scripts/lab35_reward_train.py`（数据管线复用 LAB27 pack，热启动 / 续训 / smoke 全同 LAB34）、`scripts/lab35_mpkpe_reward.py`（新增奖励项 `motion_mpkpe_l1` = −mpkpe_cm/20，weight 1.0；与 eval 同一个 compute_mpkpe）、`scripts/lab35_reward.sh`（build/train/eval/report/status）、`scripts/lab35_report.py`（读 eval/reward 与 far 基线，核 env.yaml 的奖励项，按 D50 判 (A)/(B)/(C)/(X)，出表 + 图）。冒烟通过（3 iter × 64 envs，env.yaml 里 rewards.motion_mpkpe_l1 的 weight 1.0 / scale_cm 20.0、terminations 无 error_budget）；讲义 `docs/learning/LAB35-mpkpe-reward.md`、预测 `docs/learning/LAB35-prediction.md`。自检门按 far 自身定（w000 0.998 / w100 0.844），**不写 0.95**。
  **实测**（runs/20261201-002-lab35-reward，训练 1:34:03）：判定 **(X)** —— w040 完成度 **0.263**（far 0.999）、QC@20 **0.170**（far 0.491，配对 Δ −0.321、0/10 为正），但首段 QC@20 **0.687 vs 0.492**（+0.195，10/10）、MPKPE 20.9 → 15.6、root 20.2 → 12.9；自检门 PASS（w000 0.999/0.998、w100 0.999/0.962 > far 0.844）。
  每条 rollout 在 4.7–5.4 s 被 `ee_body_pos` 终止（右腕 z 0.243–0.260 m，far 0.146–0.165 m）→ **mean vs max 错配**：奖励罚 14 body 平均、终止看 4 末端最大（D51）。
- [x] **LAB36 奖励对齐终止：逐末端 z 最大惩罚（motion_ee_z_l1）**（2026-12-01 登记，D51 决定 2；2026-12-02 跑完）：在 LAB35 的奖励上加一项 `motion_ee_z_l1 = −max_{4 ee}(|z_err|)/0.25`（weight 1.0），其余逐项同 LAB35。
  **实测**（runs/20261201-003-lab36-eez，3000 iter、均值 1.896 s/iter ≈1:35，ckpt sha c9db502c…）：判定 **(C)** —— w040 完成度 **0.300**（LAB35 0.263、far 0.999）、QC@20 **0.184**（0.170 / 0.491）、末段存活 **5.86 s**（4.94）、MPKPE 17.9 / root 15.6；自检门 PASS（w000 0.999/0.998、w100 0.999/0.981）。奖励把 8 s 均值 max|z| 从 0.107–0.130 压到 **0.090–0.098**、越界从 4.62 s 推到 **5.96 s**，但越界是 1–2 帧尖峰（0.33–0.39 m）且恰在截断处 → 奖励项只占回报 ≈1%，学不到（D52）。
- [x] **LAB37 ee-z 奖励定标：权重 1.0 → 4.0**（2026-12-02 登记，D52 决定 2；2026-12-02 跑完）：同 LAB36 形状，唯一改动 = `motion_ee_z_l1.weight` 4.0。
  **实测**（runs/20261202-002-lab37-eez4，3000 iter、均值 1.855 s/iter ≈1:33，ckpt sha 707de7c5…）：判定 **(X)** —— 主探针完成度 **0.409**、QC@20 **0.178**（LAB36 0.300 / 0.184、far 0.999 / 0.491），但 **自检门崩**（w000 QC@20 0.686；w100 **0.108 / 0.037**，1.06–2.16 s 被 left_wrist_yaw 顶线）；训练期 episode 287–322 → **143–159 步**、Mean reward 11.7–13.5 → **4.65–5.31**、ee 终止 0.8 → **12–13/iter**。→ 奖励量级压垮训练动力学（D53）。
- [ ] **LAB38 far 第二训练 seed（统计加固）**（2026-12-02 登记，D53 决定 3）：同数据 / 同协议 / 同 25 次评估，只把 agent seed 从 0 换成 1，验证 far 的完成度 0.999 与 QC@20 0.491 是否可复现；预注册判据：w040 完成度 ≥0.90 且 |ΔQC@20| ≤ 0.10 → (A) 可复现、|Δ| ≤ 0.15 → (B) 基本可复现、否则 (C)、自检门不过 → (X)；成本 ≈2 h。之后转交付收尾。 **讲义与工具已就绪（2026-12-02）**：`scripts/lab38_seed.sh`（build/train/eval/report/status；ARM=far_s1、--seed 1、RUN 默认 runs/20261202-003-lab38-far-s1）+ `scripts/lab38_report.py`（far vs far_s1 配对，协议核验 seed/terminations/rewards/packed 三件 sha，判 (A)/(B)/(C)/(X)）+ `docs/learning/LAB38-seed.md`、`LAB38-prediction.md`（5 题 8 分）。冒烟 PASS：3 iter × 64 envs 的 env.yaml `seed: 1`、packed sha 与 far 一致（ef17613d / 9f00204a / 843f0482）、报告对 far 回放判 (A) 且协议 PASS，注入 `motion_mpkpe_l1` 的负例判 FAIL。


顺序理由：先把评估类（17–19）做完闭环扰动结论，再动训练侧（20–21，贵且会换 ckpt），最后补 M2 的验证缺口（22）。
