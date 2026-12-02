#!/usr/bin/env bash
# LAB38 —— far 的第二训练 seed：同数据 / 同协议 / 同 25 次评估，只把 agent seed 0 换成 1
#
# 背景（LAB31 / D47 + LAB37 / D53）：far 臂（3 段 / 2999 帧、无奖励新增项）是当前交付基线：
#   w040 完成度 0.999、QC@20 0.491、TTFB@20 1.68 s、MPKPE 20.9 / root 20.2 cm。
#   奖励侧四次尝试（LAB34/35/36/37）都没能在冻结终止线下同时拿到完成度与 QC@20 → D53 关门，
#   但「0.999 / 0.491」只是**一个训练 seed（0）**的结果。交付前必须知道这个数有多稳。
#
# 本 lab 只训一臂：
#   far_s1 = LAB31 far 的同一份数据 / 3000 iter / 4096 envs / 热启动 / 终止项 / 25 次评估，
#            唯一改动 = agent seed 0 → 1
# 对照 = LAB31 far（seed 0）的 25 次评估（同一协议、同一评估种子 101–110 / 101–105）。
#
# 预注册判据（只看 w040 × 种子 101–110；D53 决定 3）：
#   先看自检门：w000/w100 完成度 >= 0.95 且 w100 QC@20 >= 0.60；
#   再看主探针完成度 >= 0.90；不过 → (X)
#   (A) |ΔQC@20| <= 0.10 → 可复现
#   (B) |ΔQC@20| <= 0.15 → 基本可复现（区间变宽）
#   (C) |ΔQC@20| >  0.15 → 单 seed 结论不稳
#
# 用法（项目根目录；RUN 写死，别用占位符）：
#   LAB38_RUN=runs/20261202-003-lab38-far-s1 bash scripts/lab38_seed.sh build
#   LAB38_RUN=runs/20261202-003-lab38-far-s1 bash scripts/lab38_seed.sh train
#   LAB38_RUN=runs/20261202-003-lab38-far-s1 bash scripts/lab38_seed.sh eval
#   LAB38_RUN=runs/20261202-003-lab38-far-s1 bash scripts/lab38_seed.sh report
#   LAB38_RUN=runs/20261202-003-lab38-far-s1 bash scripts/lab38_seed.sh status
set -eo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

RUN="$LAB38_RUN"
SEEDS="$(echo $LAB38_SEEDS)"
SANE_SEEDS="$(echo $LAB38_SANE_SEEDS)"
FORCE="$LAB38_FORCE"
PY="environment/.venv/bin/python"
TARGET_ITER=52998
ARM="far_s1"
SEED=1

[ -n "$RUN" ] || RUN="runs/$(date +%Y%m%d)-003-lab38-far-s1"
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

say() { echo "[lab38] $*"; }
die() { echo "[ERR] $*" >&2; exit 1; }

[ "$(basename "$RUN")" != "runs" ] || die "RUN 不能是 runs 本身（会污染 runs 根目录）"
mkdir -p "$RUN"

write_readme() {
  [ -f "$RUN/README.md" ] && return 0
  cat > "$RUN/README.md" <<'EOF'
# LAB38 far 第二训练 seed（seed 1）（待填）

## 1. 目的与假设
far 臂（3 段 / 2999 帧、无奖励新增项）是 D53 锁定的交付基线：w040 完成度 0.999、QC@20 0.491、TTFB 1.68 s。
但它只有一个训练 seed（0）。本 lab 只换 agent seed 为 1，验证这两个数是否可复现；不调数据、不调奖励、不调终止。

## 2. 协议
- 数据：fight1 S3 0–20 s + dance1 0–20 s + dance1 100–120 s（3 段 / 2999 帧，同 LAB31 far）
- 训练：3000 iter × 4096 envs × **seed 1**，热启动 scratch/model_49999.pt，终点 52998
- 奖励 / 终止项 / 事件：与 LAB31 far 完全相同（env.yaml 逐行核验）
- 评估：w040 × 种子 101–110；w000 / w100 × 101–105；held-out fight1 120–140 s × 101–105
- 主尺：完成度 + QC@20 + TTFB@20，辅以 MPKPE / root（D49）

## 3. 命令
见 docs/learning/LAB38-seed.md 第 2 节

## 4. 结果
（待填：把 lab38_quality.md 的主表与判定贴到这里）

## 5. 判定
（待填：(A)/(B)/(C)/(X)）

## 6. 文件
- arms/far_s1/ 训练日志与 ckpt（train.log 不入库），motion_packed/
- eval/far_s1/窗口/种子/ 逐帧 metrics.csv + summary.json
- lab38_quality.md|json、lab38_quality.png
EOF
  say "已写 $RUN/README.md（结果节待判分时填）"
}

build_stage() {
  local f
  for f in "$SRC_FIGHT" "$CLIP_D0" "$CLIP_D100" "$W040" "$HELDOUT"; do
    [ -f "$f" ] || die "缺数据 $f（先跑 LAB27/31 的 build 生成 dance1 窗口）"
  done
  say "数据（全部就绪，逐段 sha）："
  for f in "$SRC_FIGHT" "$CLIP_D0" "$CLIP_D100" "$W040" "$HELDOUT"; do
    say "  $(sha256sum "$f" | cut -d' ' -f1 | cut -c1-8)  $f"
  done
  [ -f scratch/model_49999.pt ] || die "缺热启动 scratch/model_49999.pt"
  say "热启动 sha $(sha256sum scratch/model_49999.pt | cut -d' ' -f1 | cut -c1-8)"
  say "本格唯一改动：agent seed 0 → $SEED"
  if [ -d "$FAR_ARMS/motion_packed" ]; then
    say "far（seed 0）的 packed 参照 sha（训练后本臂应一致）："
    for f in joint_pos.npy joint_vel.npy motion_ends.npy; do
      say "  $(sha256sum "$FAR_ARMS/motion_packed/$f" | cut -d' ' -f1 | cut -c1-8)  $f"
    done
  fi
  write_readme
}

train_stage() {
  local t0 t1 yml
  build_stage
  mkdir -p "$RUN/arms/$ARM"
  say "训练 far_s1 臂（3 段 / 2999 帧 + seed $SEED；目标 iter $TARGET_ITER）"
  t0=$(cut -d' ' -f1 /proc/uptime)
  MUJOCO_GL=egl "$PY" scripts/lab27_multiclip_train.py \
    --run-root "$RUN/arms/$ARM" --mode full --resume --seed "$SEED" --run-name "lab38-far-s1" \
    --clips "$CLIPS" 2>&1 | tee "$RUN/train.log"
  t1=$(cut -d' ' -f1 /proc/uptime)
  say "训练墙钟（/proc/uptime）：$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.0f", b-a}') s"
  yml="$(ls "$RUN"/arms/"$ARM"/logs/g1_tracking/*/params/env.yaml 2>/dev/null | tail -1 || true)"
  if [ -n "$yml" ]; then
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
  "$PY" scripts/lab38_report.py --run "$RUN" --figure \
    --title "LAB38 far seed 1 vs far seed 0 (same data / protocol)"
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
  say "arm=$ARM seed=$SEED ckpt_iter=$n w040_reps=$d"
}

cmd="$1"
case "$cmd" in
  build)  build_stage ;;
  train)  train_stage ;;
  eval)   eval_stage ;;
  report) report_stage ;;
  status) status_stage ;;
  *) die "用法：bash scripts/lab38_seed.sh build|train|eval|report|status" ;;
esac
