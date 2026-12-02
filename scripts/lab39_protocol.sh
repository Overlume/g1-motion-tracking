#!/usr/bin/env bash
# LAB39 —— 协议回归：把 M4 的 motion_global_root_pos 权重 1.5 恢复到 far 臂，其余逐项同 far
#
# 发现（2026-12-02，D55）：LAB27 起的多片段臂（LAB27/28/29/30/31/32/34/35/36/37/38）在
#   params/env.yaml 里 motion_global_root_pos 的 weight = 0.5（mjlab 默认），而 M4 是 1.5
#   （LAB06/LAB07 的结论）。与 M4 的 env.yaml 逐行 diff 只有两行：这一项 + motion_file。
#   原因：多片段训练脚本 scripts/lab27_multiclip_train.py 没传这个覆盖参数。
#   → 所有「其余全同 M4」的声明都少了这一项；对 M4 的横向对比混入了奖励权重差。
#   但 near vs far、two vs 3 段、LAB34–37 的内部对照都是 0.5 vs 0.5，不受影响。
#
# 本 lab 只训一臂：
#   far15 = LAB31 far 的同一份数据 / 3000 iter / 4096 envs / seed 0 / 热启动 / 终止项 / 25 次评估，
#           唯一改动 = motion_global_root_pos.weight 0.5 → 1.5（恢复 M4）
# 对照 = LAB31 far（seed 0）与 LAB38 far_s1（seed 1，作为分布参照）。
#
# 预注册判据（先写死；主尺 w040 × 种子 101–110）：
#   门：w000 / w100 完成度 >= 0.95 且 w100 QC@20 >= 0.60；主探针完成度 >= 0.90；不过 → (X)
#   (A) QC@20 >= 0.62            → 恢复权重后精度跨过 far 两 seed 的逐种子上限（0.618），协议漂移是精度损失的原因
#   (B) 0.52 <= QC@20 < 0.62     → 方向对但不够：权重是部分原因
#   (C) QC@20 < 0.52             → 权重 0.5/1.5 不是主因，文档只补记协议漂移
#
# 用法（项目根目录；RUN 写死，别用占位符）：
#   LAB39_RUN=runs/20261202-004-lab39-root-w15 bash scripts/lab39_protocol.sh build
#   LAB39_RUN=runs/20261202-004-lab39-root-w15 bash scripts/lab39_protocol.sh train
#   LAB39_RUN=runs/20261202-004-lab39-root-w15 bash scripts/lab39_protocol.sh eval
#   LAB39_RUN=runs/20261202-004-lab39-root-w15 bash scripts/lab39_protocol.sh report
#   LAB39_RUN=runs/20261202-004-lab39-root-w15 bash scripts/lab39_protocol.sh status
set -eo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

RUN="$LAB39_RUN"
SEEDS="$(echo $LAB39_SEEDS)"
SANE_SEEDS="$(echo $LAB39_SANE_SEEDS)"
FORCE="$LAB39_FORCE"
PY="environment/.venv/bin/python"
TARGET_ITER=52998
ARM="far15"
SEED=0
ROOT_WEIGHT=1.5

[ -n "$RUN" ] || RUN="runs/$(date +%Y%m%d)-004-lab39-root-w15"
[ -n "$SEEDS" ] || SEEDS="101 102 103 104 105 106 107 108 109 110"
[ -n "$SANE_SEEDS" ] || SANE_SEEDS="101 102 103 104 105"
[ -n "$FORCE" ] || FORCE=0

SRC_FIGHT="data/processed/fight1_s3_000s_20s.npz"
CLIP_D0="data/processed/dance1_000s_20s_gfix.npz"
CLIP_D100="data/processed/dance1_100s_20s_gfix.npz"
W040="data/processed/dance1_040s_20s_gfix.npz"
HELDOUT="data/processed/fight1_s3_120s_20s.npz"
CLIPS="$SRC_FIGHT,$CLIP_D0,$CLIP_D100"
FAR_ARMS="runs/20261129-002-lab31-nearfar/arms/far"
M4_YAML="runs/20261117-001-m4-w15-finetune/logs/g1_tracking/2026-11-17_09-25-17_m4-w15/params/env.yaml"

say() { echo "[lab39] $*"; }
die() { echo "[ERR] $*" >&2; exit 1; }

[ "$(basename "$RUN")" != "runs" ] || die "RUN 不能是 runs 本身"
mkdir -p "$RUN"

write_readme() {
  [ -f "$RUN/README.md" ] && return 0
  cat > "$RUN/README.md" <<'EOF'
# LAB39 协议回归：把 motion_global_root_pos 权重恢复到 M4 的 1.5（待填）

## 1. 目的与假设
2026-12-02 核对 env.yaml 时发现：LAB27 起所有多片段臂的 `motion_global_root_pos.weight` 是 0.5（mjlab 默认），
而 M4 是 1.5。多片段训练脚本没有传这个覆盖参数，导致「其余全同 M4」的声明少了一项。
本 lab 只改这一项（0.5 到 1.5），检验全局根漂移的奖励权重是不是 QC@20 上不去的部分原因。

## 2. 协议
- 数据：fight1 S3 0–20 s + dance1 0–20 s + dance1 100–120 s（3 段 / 2999 帧，同 LAB31 far）
- 训练：3000 iter × 4096 envs × seed 0，热启动 scratch/model_49999.pt，终点 52998
- 奖励：**唯一改动 = motion_global_root_pos.weight 0.5 到 1.5**；其余 rewards 项、terminations、events 与 far 逐行相同
- 评估：w040 × 101–110；w000 / w100 × 101–105；held-out fight1 120–140 s × 101–105
- 主尺：完成度 + QC@20 + TTFB@20，辅以 MPKPE / root（D49）

## 3. 命令
见 docs/learning/LAB39-root-weight.md 第 3 节

## 4. 结果
（待填：lab39_quality.md 的主表与判定贴到这里）

## 5. 判定
（待填：(A)/(B)/(C)/(X)）

## 6. 文件
- arms/far15/ 训练日志与 ckpt（train.log 不入库）、motion_packed/
- eval/far15/窗口/种子/ 逐帧 metrics.csv + summary.json
- lab39_quality.md|json|png
EOF
  say "已写 $RUN/README.md（结果节待判分时填）"
}

build_stage() {
  local f
  for f in "$SRC_FIGHT" "$CLIP_D0" "$CLIP_D100" "$W040" "$HELDOUT"; do
    [ -f "$f" ] || die "缺数据 $f（dance 窗口先跑 LAB27/31 的 build 生成）"
  done
  say "数据（逐段 sha）："
  for f in "$SRC_FIGHT" "$CLIP_D0" "$CLIP_D100" "$W040" "$HELDOUT"; do
    say "  $(sha256sum "$f" | cut -d' ' -f1 | cut -c1-8)  $f"
  done
  [ -f scratch/model_49999.pt ] || die "缺热启动 scratch/model_49999.pt"
  say "热启动 sha $(sha256sum scratch/model_49999.pt | cut -d' ' -f1 | cut -c1-8)"
  say "本格唯一改动：motion_global_root_pos.weight 0.5 到 $ROOT_WEIGHT"
  [ -f "$M4_YAML" ] || die "缺 M4 的 env.yaml（$M4_YAML）"
  say "证据 1（M4）：$(grep -A6 'motion_global_root_pos:' "$M4_YAML" | grep weight | head -1)"
  FAR_YAML="$(ls "$FAR_ARMS"/logs/g1_tracking/*/params/env.yaml 2>/dev/null | tail -1 || true)"
  [ -n "$FAR_YAML" ] || die "缺 far 的 env.yaml"
  say "证据 2（far）：$(grep -A6 'motion_global_root_pos:' "$FAR_YAML" | grep weight | head -1)"
  for f in joint_pos.npy joint_vel.npy motion_ends.npy; do
    say "far 的 packed 参照 sha：$(sha256sum "$FAR_ARMS/motion_packed/$f" | cut -d' ' -f1 | cut -c1-8)  $f"
  done
  write_readme
}

train_stage() {
  local t0 t1 yml
  build_stage
  mkdir -p "$RUN/arms/$ARM"
  say "训练 far15（3 段 / 2999 帧 + root weight $ROOT_WEIGHT；目标 iter $TARGET_ITER）"
  t0=$(cut -d' ' -f1 /proc/uptime)
  MUJOCO_GL=egl "$PY" scripts/lab27_multiclip_train.py \
    --run-root "$RUN/arms/$ARM" --mode full --resume --seed "$SEED" --run-name "lab39-far-w15" \
    --root-weight "$ROOT_WEIGHT" --clips "$CLIPS" 2>&1 | tee "$RUN/train.log"
  t1=$(cut -d' ' -f1 /proc/uptime)
  say "训练墙钟（/proc/uptime）：$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.0f", b-a}') s"
  yml="$(ls "$RUN"/arms/"$ARM"/logs/g1_tracking/*/params/env.yaml 2>/dev/null | tail -1 || true)"
  if [ -n "$yml" ]; then
    say "权重核验（env.yaml）：$(grep -A6 'motion_global_root_pos:' "$yml" | grep weight | head -1)"
    say "seed 核验：$(grep -m1 '^seed: ' "$yml" || echo 缺 seed)"
  else
    say "[warn] 找不到 env.yaml，训练没起来？"
  fi
}

ckpt_of() {
  local ck
  ck="$(ls "$RUN"/arms/"$ARM"/logs/g1_tracking/*/model_*.pt 2>/dev/null | grep -v "/pretrained/" | sort -V | tail -1 || true)"
  [ -n "$ck" ] || die "找不到 ckpt（$RUN/arms/$ARM/logs/g1_tracking/*/model_*.pt）；先跑 train"
  echo "$ck"
}

eval_one() {
  local ck="$1" w="$2" mo="$3" s="$4" out
  [ -f "$mo" ] || die "缺窗口数据 $mo"
  out="$RUN/eval/$ARM/$w/seed$s"
  if [ -f "$out/summary.json" ] && [ "$FORCE" != "1" ]; then
    say "skip $w/seed$s（已有 summary.json）"
    return 0
  fi
  mkdir -p "$out"
  say "$w/seed$s"
  MUJOCO_GL=egl "$PY" scripts/eval_tracking.py \
    --checkpoint-file "$ck" --motion-file "$mo" --seed "$s" --out "$out" \
    > "$out/eval.log" 2>&1 || echo "[ERR] $w/seed$s 失败"
}

eval_stage() {
  local ck n s up0 up1
  up0=$(cut -d' ' -f1 /proc/uptime)
  ck="$(ckpt_of)"
  n="$(basename "$ck" .pt | cut -d_ -f2)"
  [ "$n" -ge "$TARGET_ITER" ] || die "ckpt 只到 iter $n（< $TARGET_ITER），先跑 train"
  say "ckpt：$ck（iter $n，sha $(sha256sum "$ck" | cut -d' ' -f1)）"
  for s in $SEEDS; do eval_one "$ck" w040 "$W040" "$s"; done
  for s in $SANE_SEEDS; do eval_one "$ck" w000 "$CLIP_D0" "$s"; done
  for s in $SANE_SEEDS; do eval_one "$ck" w100 "$CLIP_D100" "$s"; done
  for s in $SANE_SEEDS; do eval_one "$ck" heldout "$HELDOUT" "$s"; done
  up1=$(cut -d' ' -f1 /proc/uptime)
  say "评估墙钟（/proc/uptime）：$(awk -v a="$up0" -v b="$up1" 'BEGIN{printf "%.0f", b-a}') s"
}

report_stage() {
  "$PY" scripts/lab39_report.py --run "$RUN" --figure \
    --title "LAB39 far + root weight 1.5 (M4 value) vs far seed 0"
}

status_stage() {
  local ck n d
  say "run：$RUN"
  ck="$(ls "$RUN"/arms/"$ARM"/logs/g1_tracking/*/model_*.pt 2>/dev/null | grep -v "/pretrained/" | sort -V | tail -1 || true)"
  n="-"
  if [ -n "$ck" ]; then n="$(basename "$ck" .pt | cut -d_ -f2)"; fi
  d=0
  if ls -d "$RUN"/eval/"$ARM"/w040/seed* >/dev/null 2>&1; then
    d=$(ls -d "$RUN"/eval/"$ARM"/w040/seed* | wc -l)
  fi
  say "arm=$ARM root_weight=$ROOT_WEIGHT ckpt_iter=$n w040_reps=$d"
}

cmd="$1"
case "$cmd" in
  build)  build_stage ;;
  train)  train_stage ;;
  eval)   eval_stage ;;
  report) report_stage ;;
  status) status_stage ;;
  *) die "用法：bash scripts/lab39_protocol.sh build|train|eval|report|status" ;;
esac
