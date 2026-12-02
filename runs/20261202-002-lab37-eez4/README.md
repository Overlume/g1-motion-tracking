# LAB37 ee-z 奖励定标（权重 4.0）—— 判定 (X)：训练动力学被压垮

## 1. 目的与假设

LAB36（D52）证明「逐末端 z 最大惩罚」方向对、量级不够：8 s 不终止诊断里均值 max|z| 从 0.107–0.130 压到 0.090–0.098、首次越界从 4.62 s 推到 5.96 s，但 1–2 帧尖峰（0.33–0.39 m）仍在 6.0 s 附近砍掉 rollout。训练末期 `Episode_Reward/motion_ee_z_l1 = −0.107` vs `motion_mpkpe_l1 = −0.428`、总回报 ≈11.7–13.5，ee-z 项只占 ≈1%。

**假设**：把 ee-z 权重提到 4.0（= 两项量级比 0.428 : 0.107 ≈ 4），让它与 mpkpe 同量级，均值 z 误差会再降、越界推迟，完成度回到 ≥0.90 且 QC@20 仍高于 far。

## 2. 协议（单因素：只改一个权重）

| 项 | LAB36 eez | LAB37 eez4 |
|---|---|---|
| 数据 | fight1 S3 0–20 s + dance1 0–20 s + dance1 100–120 s（3 段 / 2999 帧） | **相同** |
| 训练 | 3000 iter × 4096 envs × seed 0，热启动 `scratch/model_49999.pt`，终点 52998 | **相同** |
| 奖励 | `motion_mpkpe_l1`（1.0 / 20 cm）+ `motion_ee_z_l1`（w **1.0** / 0.25 m） | **ee-z weight = 4.0** |
| 终止项 | time_out / motion_end / anchor_pos / anchor_ori / ee_body_pos | **相同** |
| 评估 | w040 × 101–110、w000/w100 × 101–105、held-out × 101–105 | **相同** |
| 主尺 | 完成度 + QC@20 + TTFB@20，辅 MPKPE/root（D49 / D52） | **相同** |

ckpt：`runs/20261202-002-lab37-eez4/arms/eez4/logs/g1_tracking/2026-12-02_12-17-26_lab37-eez4/model_52998.pt`，sha256 前缀 `707de7c5…`；3000 条 Iteration time、均值 **1.855 s/iter**（≈1:33）。

协议核验 PASS：`env.yaml` 里 `motion_mpkpe_l1` weight 1.0 / scale_cm 20.0、`motion_ee_z_l1` weight **4.0** / scale_m 0.25，terminations 与 LAB31 far 相同（无 error_budget）。

## 3. 命令

```bash
export LAB37_RUN=runs/20261202-002-lab37-eez4
bash scripts/lab37_reward.sh build
bash scripts/lab37_reward.sh train
bash scripts/lab37_reward.sh eval
bash scripts/lab37_reward.sh report
```

## 4. 结果

### 4.1 主探针 w040（10 种子）

| 臂 | 完成度 | QC@15 | QC@20 | QC@25 | TTFB@20 中位 (s) | 末段存活 (s) | MPKPE (cm) | root (cm) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| far（基线） | 0.999 | 0.266 | 0.491 | 0.705 | 1.68 | 19.96 | 20.9 | 20.2 |
| reward（LAB35） | 0.263 | 0.139 | 0.170 | 0.214 | 3.19 | 4.94 | 15.6 | 12.9 |
| eez（LAB36） | 0.300 | 0.159 | 0.184 | 0.252 | 3.15 | 5.86 | 17.9 | 15.6 |
| **eez4（本格）** | **0.409** | **0.120** | **0.178** | **0.263** | **2.24** | **8.12** | **21.0** | **18.2** |

配对差：eez4 − eez **−0.006**（1/10 为正）、eez4 − reward **+0.008**（8/10）、eez4 − far **−0.313**（0/10）。

### 4.2 训练窗与 held-out（各 5 种子）—— 自检门崩了

| 窗口 | 完成度 | QC@20 | MPKPE (cm) | root (cm) |
| --- | --- | --- | --- | --- |
| w000 | 0.999 | **0.686**（LAB36 0.998） | 16.4 | 15.4 |
| w100 | **0.108**（LAB36 0.999） | **0.037**（LAB36 0.981） | 16.5 | 15.2 |
| held-out | 0.103 | 0.073 | 15.0 | 10.1 |

w100 的 5 个种子全部在 **1.06–2.16 s** 被 `ee_body_pos` 终止（每段 13–16 次 reset，reset_terms 全是 `ee_body_pos`）；诊断（`scripts/lab35_diag_ee.py`）显示是 **left_wrist_yaw_link** 顶线：s101 0.250 m @2.14 s、s102 0.244 m @1.04 s。

### 4.3 训练期就已经塌了

| 指标（训练末期） | LAB36 eez | LAB37 eez4 |
|---|---|---|
| Mean episode length | 287–322 步 | **143–159 步** |
| Mean reward | 11.7–13.5 | **4.65–5.31** |
| `Episode_Termination/ee_body_pos` | 0.67–0.88 /iter | **12.2–12.8 /iter** |
| `Episode_Reward/motion_mpkpe_l1` | −0.428 | **−0.199** |
| `Episode_Reward/motion_ee_z_l1` | −0.107 | **−0.158**（w 4.0） |

## 5. 判定

**(X)** 训练窗自检门未过：w100 完成度 0.108 < 0.95、w100 QC@20 0.037 < 0.60。

预注册判据（D52 决定 2，跑前写死）：(A) 完成度 ≥0.90 且 QC@20 ≥0.60；(B) 完成度 ≥0.90 且 QC@20 <0.60；(C) 完成度 0.30–0.90；(X) 完成度 <0.30 或自检门不过。

## 6. 判读（四条）

1. **权重 4.0 不是「更用力地推同一方向」，而是把训练动力学压垮了**：训练期 episode 从 287–322 步砍到 **143–159 步**、ee 终止从 ≈0.8/iter 涨到 **12–13/iter**、总回报 11.7–13.5 → **4.65–5.31**。策略在训练中大部分时间都在 3 s 内被砍，学不到长视界。
2. **快片段更早顶线，而不是更晚**：w100 在 1.06–2.16 s 就被 `left_wrist_yaw` 顶穿（LAB36 是 5.7–6.0 s 的 `right_wrist_yaw`）。强惩罚下策略的肢体行为反而更容易在快片段产生 z 尖峰，这与「加大权重 = 更安全」的直觉相反。
3. **精度没有换回来**：w040 MPKPE **21.0** / root 18.2（LAB36 17.9 / 15.6、far 20.9 / 20.2），w000 QC@20 从 0.998 掉到 **0.686**——训练窗精度也退化了。即「强 ee-z 惩罚」把策略推回了 far 的追踪质量，却没换来 QC。
4. **完成度 0.409 / 末段存活 8.12 s 是幸存者偏差**：w040 上确实比 LAB36 活得久，但代价是 w100（训练窗）1–2 s 就死、总回报腰斩。自检门就是为这种情况设的——(X) 优先于「主探针看起来变好」。

## 7. 异常与排查

- **report 判 (X) 而不是 (C)**：按预注册顺序 (X) 先判；主探针完成度 0.409 落在 (C) 区间，但自检门不过就只能是 (X)。
- **w100 每段 13–16 次 reset 而 w000 只有 1 次**：不是 eval 脚本问题，是快片段上的真实行为（w000 只在 motion_end 重置）。
- **训练 reward 为什么低**：episode 短 → 累计回报少；`Episode_Reward/motion_mpkpe_l1` 反而更接近 0（−0.199），因为存活步少、平均误差被截断。不能把这个数当「精度变好」。

## 8. 文件

- `arms/eez4/`：训练日志、`params/env.yaml`、`model_52998.pt`（train.log 不入库）
- `eval/eez4/{w040,w000,w100,heldout}/seed*/`：25 个 metrics.csv + summary.json（eval 不入库）
- `lab37_quality.md|json|png`：四臂判分表、逐种子、图
- 代码：`scripts/lab37_reward.sh`、`lab37_report.py`；训练复用 `lab36_reward_train.py` / `lab36_ee_z_reward.py`

## 9. 下一步

- 按 D52 决定 3，**奖励侧精度路线关门**：不再做权重定标、不再换奖励形状；结论写进 D53。
- 转 **LAB38 = far 第二训练 seed（seed 1）**：验证 0.999 / 0.491 是否可复现（当前所有 far 数字都来自 1 个训练 seed），成本 ≈2 h；随后交付收尾。

## 10. 追溯

- 提交：见 `git log --oneline`（`feat(lab37): ...`）
- 判分脚本：`scripts/lab37_report.py`（四臂 far / reward / eez / eez4）
- 协议核验：`lab37_quality.json` 的 `reward_cfg_ok=true`（weight 4.0）
