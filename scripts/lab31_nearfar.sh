#!/usr/bin/env bash
# LAB31 —— near vs far 等数量对照：两个臂都是 3 段，都留出 dance1 40–60 s
#
# 要回答的问题（LAB30 的机制没分离）：
#   LAB27（2 段：fight1 + dance1 0–20 s）在 40–60 s 上 0.055；
#   LAB30（5 段：fight1 + 0/20/60/100 s）在 40–60 s 上 0.999。
#   2 → 5 段同时改了「片段数」和「新增片段是否贴着留出窗」，所以不知道是哪一个起作用。
#
# 本 lab 固定片段数 = 3，只改「新增的两段离留出窗多远」：
#   near = fight1 + dance1 20–40 s + 60–80 s   ← 两段都紧贴留出窗 40–60 s
#   far  = fight1 + dance1 0–20 s + 100–120 s  ← 距离 20 s / 40 s
#
# 预注册判据（只看留出窗 40–60 s 的完成度）：
#   (N) 邻接成立：near ≥ 0.95 且 far ≤ 0.60，Δ = near − far ≥ +0.20
#   (F) 片段数/多样性：两臂都 ≥ 0.95，且 |Δ| < 0.10
#   (X) 3 段不够：两臂都 < 0.60
#   (M) 中间态：其余（再看精度与 in-sample 自检）
#
# 用法（项目根目录）：
#   RUN=runs/20261129-002-lab31-nearfar
#   LAB31_RUN="$RUN" bash scripts/lab31_nearfar.sh build
#   LAB31_RUN="$RUN" bash scripts/lab31_nearfar.sh train     # 可中断，重跑同一条 = 续训
#   LAB31_RUN="$RUN" bash scripts/lab31_nearfar.sh eval
#   LAB31_RUN="$RUN" bash scripts/lab31_nearfar.sh report
#   LAB31_RUN="$RUN" bash scripts/lab31_nearfar.sh status
set -eo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

RUN="$LAB31_RUN"
SEEDS="$(echo $LAB31_SEEDS)"
SANE_SEEDS="$(echo $LAB31_SANE_SEEDS)"
FORCE="$LAB31_FORCE"
PY="environment/.venv/bin/python"
TARGET_ITER=52998
ARMS="near far"

[ -n "$RUN" ] || RUN="$(ls -d runs/*-lab31-nearfar 2>/dev/null | sort | tail -1 || true)"
[ -n "$RUN" ] || RUN="runs/20261129-002-lab31-nearfar"
[ -n "$SEEDS" ] || SEEDS="101 102 103 104 105 106 107 108 109 110"
[ -n "$SANE_SEEDS" ] || SANE_SEEDS="101 102 103 104 105"
[ -n "$FORCE" ] || FORCE=0

say() { echo "[lab31] $*"; }
die() { echo "[ERR] $*" >&2; exit 1; }

[ "$(basename "$RUN")" != "runs" ] || die "RUN 不能是 runs 本身（会污染 runs 根目录）"

SRC_FIGHT="data/processed/fight1_s3_000s_20s.npz"

clip_dance() {
  printf 'data/processed/dance1_%03ds_20s_gfix.npz' "$1"
}

arm_clips() {
  case "$1" in
    near) echo "$SRC_FIGHT,$(clip_dance 20),$(clip_dance 60)" ;;
    far)  echo "$SRC_FIGHT,$(clip_dance 0),$(clip_dance 100)" ;;
    *) die "未知臂 $1" ;;
  esac
}

arm_insample() {
  case "$1" in
    near) echo "w020 w060" ;;
    far)  echo "w000 w100" ;;
  esac
}

ckpt_of() {
  local arm="$1" ck
  ck="$(ls "$RUN"/arms/"$arm"/logs/g1_tracking/*/model_*.pt 2>/dev/null | grep -v "/pretrained/" | sort -V | tail -1 || true)"
  [ -n "$ck" ] || die "找不到 $arm 的 ckpt（$RUN/arms/$arm/logs/g1_tracking/*/model_*.pt）；先跑 train"
  echo "$ck"
}

iter_of() {
  basename "$1" .pt | cut -d_ -f2
}

motion_of() {
  case "$1" in
    heldout) echo "data/processed/fight1_s3_120s_20s.npz" ;;
    w000) echo "data/processed/dance1_000s_20s_gfix.npz" ;;
    w020) echo "data/processed/dance1_020s_20s_gfix.npz" ;;
    w040) echo "data/processed/dance1_040s_20s_gfix.npz" ;;
    w060) echo "data/processed/dance1_060s_20s_gfix.npz" ;;
    w080) echo "data/processed/dance1_080s_20s_gfix.npz" ;;
    w100) echo "data/processed/dance1_100s_20s_gfix.npz" ;;
    *) die "未知窗口 $1" ;;
  esac
}

build_stage() {
  local s out
  [ -f "$SRC_FIGHT" ] || die "缺 $SRC_FIGHT"
  for s in 0 20 40 60 80 100; do
    out="$(clip_dance "$s")"
    if [ -f "$out" ]; then
      say "已有 $out（sha $(sha256sum "$out" | cut -d' ' -f1 | cut -c1-8)）"
    else
      say "现场生成 dance1 $s-$((s+20)) s → $out（要过 D41 闸门）"
      "$PY" scripts/lab27_ground_fix.py --src data/processed/lafan_dance1_subject1.npz \
        --start-s "$s" --dur-s 20 --out "$out" || die "地面校正失败或闸门 FAIL：$out"
    fi
  done
  say "near 臂：$(arm_clips near)"
  say "far  臂：$(arm_clips far)"
  say "两臂都留出：dance1 40–60 s（w040）"
}

train_stage() {
  local arm
  build_stage
  for arm in $ARMS; do
    mkdir -p "$RUN/arms/$arm"
    say "训练 $arm 臂（3 段，热启动 scratch/model_49999.pt，目标 iter $TARGET_ITER）"
    "$PY" scripts/lab27_multiclip_train.py \
      --run-root "$RUN/arms/$arm" --mode full --resume --run-name "lab31-$arm" \
      --clips "$(arm_clips "$arm")"
  done
}

eval_one() {
  local arm="$1" ck="$2" w="$3" s="$4" mo out
  mo="$(motion_of "$w")"
  [ -f "$mo" ] || die "缺窗口数据 $mo"
  out="$RUN/eval/$arm/$w/seed$s"
  if [ -f "$out/summary.json" ] && [ "$FORCE" != "1" ]; then
    say "skip $arm/$w/seed$s（已有 summary.json）"
    return 0
  fi
  mkdir -p "$out"
  say "$arm/$w/seed$s"
  MUJOCO_GL=egl "$PY" scripts/eval_tracking.py \
    --checkpoint-file "$ck" --motion-file "$mo" --seed "$s" --out "$out" \
    > "$RUN/eval/$arm/$w/seed$s.log" 2>&1 || echo "[ERR] $arm/$w/seed$s 失败"
}

eval_stage() {
  local arm ck n w s up0 up1
  up0=$(cut -d' ' -f1 /proc/uptime)
  for arm in $ARMS; do
    ck="$(ckpt_of "$arm")"
    n="$(iter_of "$ck")"
    [ "$n" -ge "$TARGET_ITER" ] || die "$arm 的 ckpt 只到 iter $n（< $TARGET_ITER），先跑 train"
    say "$arm ckpt：$ck（iter $n，sha $(sha256sum "$ck" | cut -d' ' -f1)）"
    for s in $SEEDS; do
      eval_one "$arm" "$ck" w040 "$s"
    done
    for w in $(arm_insample "$arm"); do
      for s in $SANE_SEEDS; do
        eval_one "$arm" "$ck" "$w" "$s"
      done
    done
    for s in $SANE_SEEDS; do
      eval_one "$arm" "$ck" heldout "$s"
    done
  done
  up1=$(cut -d' ' -f1 /proc/uptime)
  say "评估墙钟（/proc/uptime）：$(awk -v a="$up0" -v b="$up1" 'BEGIN{printf "%.0f", b-a}') s"
}

report_stage() {
  "$PY" scripts/lab31_report.py --run "$RUN" --figure \
    --title "LAB31 near vs far (3 clips each, same held-out window 40-60 s)"
}

status_stage() {
  local arm ck n d
  say "run：$RUN"
  for arm in $ARMS; do
    ck="$(ls "$RUN"/arms/"$arm"/logs/g1_tracking/*/model_*.pt 2>/dev/null | grep -v "/pretrained/" | sort -V | tail -1 || true)"
    n="-"
    if [ -n "$ck" ]; then n="$(iter_of "$ck")"; fi
    d=$(ls -d "$RUN"/eval/"$arm"/w040/seed* 2>/dev/null | wc -l || true)
    say "arm=$arm ckpt_iter=$n w040_reps=$d"
  done
}

cmd="$1"
case "$cmd" in
  build)  build_stage ;;
  train)  train_stage ;;
  eval)   eval_stage ;;
  report) report_stage ;;
  status) status_stage ;;
  *) die "用法：bash scripts/lab31_nearfar.sh build|train|eval|report|status" ;;
esac
