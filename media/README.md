# 运动片段（media/）

本目录放 5 个定性展示用的动画（GIF），覆盖项目从基线到扰动边界的几个阶段：官方预训练 → 单段特化（M4）→ 3 段泛化（LAB31 far）→ 受控外力下的「踉跄未倒」与「倒地」。全部由冻结检查点离线回放渲染，不参与任何指标统计；指标以 [docs/REPORT.md](../docs/REPORT.md) 与各 run 的 summary 为准。

## 文件

| 文件 | 阶段 | 检查点 | 动作与窗口 | 协议 | 参考结果 |
| --- | --- | --- | --- | --- | --- |
| [01-official-dance1.gif](01-official-dance1.gif) | 官方预训练基线 | `model_49999.pt`（sha256 `f1bc404f…`） | dance1 0–20 s | 终止开、单 env、启动 DR 关 | 完成度 1.000，MPKPE 10.74 cm（REPORT §2.1） |
| [02-m4-fight1.gif](02-m4-fight1.gif) | 单段特化（M4） | `model_52998.pt`（sha256 `fc8f975b…`） | fight1 S3 0–20 s（训练段） | 同上 | 完成度 0.999，root 3.90 cm（REPORT §2.4） |
| [03-far-w040.gif](03-far-w040.gif) | 3 段泛化（LAB31 far） | `model_52998.pt`（sha256 `d5a468dd…`） | dance1 40–60 s（训练时未见的探针窗） | 同上 | 完成度 0.999，QC@20 0.491，MPKPE 20.9 cm（D46/D49） |
| [04-push300-recover.gif](04-push300-recover.gif) | LAB12 受控扰动 | M4 `model_52998.pt` | fight1 S3 0–20 s，8.0 s 起在 torso_link 施加 −x 300 N × 0.2 s | 终止关、推后看 3.2 s | 踉跄后退、下蹲缓冲，片段结束时未倒地（该格 5 个种子里 4 个未倒） |
| [05-push600-fall.gif](05-push600-fall.gif) | LAB12 受控扰动 | M4 `model_52998.pt` | fight1 S3 0–20 s，8.0 s 起施加 +y 600 N × 0.2 s | 终止关 | 约 8.5 s 被推倒并躺地（该格 5/5 倒地） |

绿色半透明的人形是参考动作（mjlab tracking 的 ghost 可视化），不是第二个机器人；它停在动作参考的位置，便于看出策略偏离参考的程度。

## 渲染与转码参数

- 渲染：`scripts/replay_policy.py`（MuJoCo Warp offscreen，960×540，50 fps，单 env，`--camera follow --camera-min-distance 2.3 --camera-elevation -8 --camera-azimuth 225`）。
- 启动 DR：关（`--keep-dr` 未开），保证同一 seed 可复现。
- 片段 01–03：默认 seed 0，各录 400 步（8.0 s）；片段 04–05：`--seed 101`，各录 570 步（11.4 s），再截取推前 1.2 s 到推后约 3 s。
- GIF：ffmpeg 560 px 宽、12 fps、128 色（palettegen/paletteuse），原始 mp4 在 `outputs/videos/`（已 gitignore，可按下面的命令重渲染）。

## 复现

以片段 03 为例（片段 01/02 只需换检查点与动作文件、去掉 seed）：

```bash
MUJOCO_GL=egl environment/.venv/bin/python scripts/replay_policy.py \
  --checkpoint-file runs/20261129-002-lab31-nearfar/arms/far/logs/g1_tracking/2026-11-29_20-55-00_lab31-far/model_52998.pt \
  --motion-file data/processed/dance1_040s_20s_gfix.npz \
  --video-length 400 --width 960 --height 540 --tag far-w040 \
  --camera follow --camera-min-distance 2.3 --camera-elevation -8 --camera-azimuth 225
```

片段 05 的扰动部分：

```bash
MUJOCO_GL=egl environment/.venv/bin/python scripts/replay_policy.py \
  --checkpoint-file runs/20261117-001-m4-w15-finetune/logs/g1_tracking/2026-11-17_09-25-17_m4-w15/model_52998.pt \
  --motion-file data/processed/fight1_s3_000s_20s.npz \
  --perturb-body torso_link --perturb-force=0,600,0 \
  --perturb-start-s 8.0 --perturb-duration-s 0.2 --ignore-terminations --seed 101 \
  --video-length 570 --width 960 --height 540 --tag push600 \
  --camera follow --camera-min-distance 2.3 --camera-elevation -8 --camera-azimuth 225
```

转 GIF：

```bash
ffmpeg -y -ss 6.8 -t 4.6 -i <mp4> -vf "fps=12,scale=560:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer:bayer_scale=5" media/04-push300-recover.gif
```

## 读法

- GIF 只回答「这段动作看起来像不像」「被推之后倒没倒」，不回答完成度、跟踪精度或边界数值。
- 片段 04/05 关了终止项，这是 LAB12 的恢复口径，与训练/评估协议（终止开）不同；因此这两段不能拿来报完成度。
- 片段 03 的 0.999 只说明「没被终止」；同一批 rollout 的 QC@20 是 0.491，即约一半时间不在 20 cm 预算内（D49/D54）。
- 记录时以 20 s 片段与 8 s 回放为准；GIF 的时长、帧率经过压缩，不用于逐帧核对。
