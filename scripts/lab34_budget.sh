#!/usr/bin/env bash
# LAB34 —— 训练期「误差预算」终止：把「别被 z 终止」换成「别出 20 cm 预算」
#
# 背景（LAB33 / D49）：3 段臂完成度 0.999，但同一批 rollout 只有 49–61% 的步数同时把
#   MPKPE 与 root_xy 压在 20 cm 内（QC@20 = 0.589 / 0.491）；near 与 far 的完成度 Δ = 0.000，
#   QC@20 Δ = +0.098（10/10）。根因是训练期终止只看 z（anchor_pos ±0.25 m / ee_body_pos z），
#   与「跟得准」解耦。
#
# 本 lab 只训一臂：
#   budget = LAB31 far 的同一份数据（fight1 S3 0–20 s + dance1 0–20 s + dance1 100–120 s，
#            3 段 / 2999 帧）+ 新增终止项：
#              mpkpe > 20 cm 或 root_xy > 20 cm 连续 0.5 s（25 步 @50 fps）→ 终止
#            启动豁免 0.5 s（25 步），time_out=False。
#   其余全部与 LAB31 far 相同：3000 iter × 4096 envs × seed 0、热启动 model_49999、终点 52998。
#   对照 = LAB31 far 的 25 次评估（w040 × 10、w000/w100 × 5、held-out × 5），同一协议。
#
# 预注册判据（只看 w040 × 种子 101–110）：
#   (A) QC@20 >= 0.75 且完成度 >= 0.90  → 修终止有效
#   (B) QC@20 0.60–0.75 或完成度 0.60–0.90 → 部分有效 / 付了代价
#   (C) QC@20 <= 0.60 → 终止不够，下一枪转奖励侧
#   (X) 自检门 < 0.95 或主探针完成度 < 0.30 → 终止过狠（单因素改 1.0 s 或 30 cm 重跑并记录）
#
# 用法（项目根目录；RUN 写死，别用占位符）：
#   RUN=runs/20261201-001-lab34-budget
#   LAB34_RUN="$RUN" bash scripts/lab34_budget.sh build
#   LAB34_RUN="$RUN" bash scripts/lab34_budget.sh train    # 可中断，重跑同一条 = 续训
#   LAB34_RUN="$RUN" bash scripts/lab34_budget.sh eval
#   LAB34_RUN="$RUN" bash scripts/lab34_budget.sh audit    # 可选：训练等价环境下数终止项
#   LAB34_RUN="$RUN" bash scripts/lab34_budget.sh report
#   LAB34_RUN="$RUN" bash scripts/lab34_budget.sh status
set -eo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

RUN="$LAB34_RUN"
SEEDS="$(echo $LAB34_SEEDS)"
SANE_SEEDS="$(echo $LAB34_SANE_SEEDS)"
FORCE="$LAB34_FORCE"
PY="environment/.venv/bin/python"
TARGET_ITER=52998
ARM="budget"
MPKPE_TH=20
ROOT_TH=20
WINDOW_S=0.5
GRACE_S=0.5

[ -n "$RUN" ] || RUN="runs/$(date +%Y%m%d)-001-lab34-budget"
[ -n "$SEEDS" ] || SEEDS="101 102 103 104 105 106 107 108 109 110"
[ -n "$SANE_SEEDS" ] || SANE_SEEDS="101 102 103 104 105"
[ -n "$FORCE" ] || FORCE=0

SRC_FIGHT="data/processed/fight1_s3_000s_20s.npz"
CLIP_D0="data/processed/dance1_000s_20s_gfix.npz"
CLIP_D100="data/processed/dance1_100s_20s_gfix.npz"
W040="data/processed/dance1_040s_20s_gfix.npz"
HELDOUT="data/processed/fight1_s3_120s_20s.npz"
CLIPS="$SRC_FIGHT,$CLIP_D0,$CLIP_D100"

say() { echo "[lab34] $*"; }
die() { echo "[ERR] $*" >&2; exit 1; }

[ "$(basename "$RUN")" != "runs" ] || die "RUN 不能是 runs 本身（会污染 runs 根目录）"
mkdir -p "$RUN"

write_readme() {
  [ -f "$RUN/README.md" ] && return 0
  cat > "$RUN/README.md" <<'EOF'
# LAB34 训练期误差预算终止（待填）

## 1. 目的与假设
把训练期终止从「只看 z（anchor_pos / ee_body_pos ±0.25 m）」改成「看跟踪精度」：
mpkpe > 20 cm 或 root_xy > 20 cm 连续 0.5 s 即终止。假设：终止项与评估主尺（QC@20）对齐后，
同样的数据与算力能把 QC@20 从 far 基线的 0.491 拉起来。

## 2. 协议
- 数据：fight1 S3 0–20 s + dance1 0–20 s + dance1 100–120 s（3 段 / 2999 帧，同 LAB31 far）
- 训练：3000 iter × 4096 envs × seed 0，热启动 scratch/model_49999.pt，终点 52998
- 新增终止项：mpkpe > 20 cm 或 root_xy > 20 cm，连续 25 步（0.5 s @50 fps）；启动豁免 25 步
- 评估：w040 × 种子 101–110；w000 / w100 × 101–105；held-out fight1 120–140 s × 101–105
- 主尺：QC@20 + TTFB@20，辅以完成度 / MPKPE / root（口径见 D49）

## 3. 命令
见 docs/learning/LAB34-budget-term.md 第 2 节

## 4. 结果
（待填：把 lab34_quality.md 的主表与判定贴到这里）

## 5. 判定
（待填：(A)/(B)/(C)/(X)）

## 6. 文件
- arms/budget/ 训练日志与 ckpt（train.log 不入库）
- eval/budget/窗口/种子/ 逐帧 metrics.csv + summary.json
- lab34_quality.md|json、lab34_quality.png、audit/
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
  say "预算终止：mpkpe > $MPKPE_TH cm 或 root_xy > $ROOT_TH cm 连续 $WINDOW_S s（豁免 $GRACE_S s）"
  write_readme
}

train_stage() {
  local t0 t1
  build_stage
  mkdir -p "$RUN/arms/$ARM"
  say "训练 budget 臂（3 段 / 2999 帧 + 误差预算终止；目标 iter $TARGET_ITER）"
  t0=$(cut -d' ' -f1 /proc/uptime)
  MUJOCO_GL=egl "$PY" scripts/lab34_budget_train.py \
    --run-root "$RUN/arms/$ARM" --mode full --resume --run-name "lab34-budget" \
    --clips "$CLIPS" --mpkpe-th-cm "$MPKPE_TH" --root-th-cm "$ROOT_TH" \
    --window-s "$WINDOW_S" --grace-s "$GRACE_S" 2>&1 | tee "$RUN/train.log"
  t1=$(cut -d' ' -f1 /proc/uptime)
  say "训练墙钟（/proc/uptime）：$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.0f", b-a}') s"
  say "终止项计数（train.log 最后一次）："
  grep -E "Episode_Termination/" "$RUN/train.log" | tail -8 || true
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
  for s in $SEEDS; do
    eval_one "$ck" w040 "$W040" "$s"
  done
  for s in $SANE_SEEDS; do
    eval_one "$ck" w000 "$CLIP_D0" "$s"
  done
  for s in $SANE_SEEDS; do
    eval_one "$ck" w100 "$CLIP_D100" "$s"
  done
  for s in $SANE_SEEDS; do
    eval_one "$ck" heldout "$HELDOUT" "$s"
  done
  up1=$(cut -d' ' -f1 /proc/uptime)
  say "评估墙钟（/proc/uptime）：$(awk -v a="$up0" -v b="$up1" 'BEGIN{printf "%.0f", b-a}') s"
}

audit_stage() {
  local ck
  ck="$(ckpt_of)"
  say "终止项审计（训练等价环境，64 envs × 1000 steps）"
  MUJOCO_GL=egl "$PY" scripts/lab34_audit_terms.py --checkpoint-file "$ck" \
    --motion-file "$W040" --out "$RUN/audit/w040" --seed 101 --steps 1000 \
    --mpkpe-th-cm "$MPKPE_TH" --root-th-cm "$ROOT_TH" --window-s "$WINDOW_S" --grace-s "$GRACE_S"
  MUJOCO_GL=egl "$PY" scripts/lab34_audit_terms.py --checkpoint-file "$ck" \
    --motion-file "$RUN/arms/$ARM/motion_packed" --out "$RUN/audit/packed" --seed 101 --steps 1000 \
    --mpkpe-th-cm "$MPKPE_TH" --root-th-cm "$ROOT_TH" --window-s "$WINDOW_S" --grace-s "$GRACE_S"
}

report_stage() {
  "$PY" scripts/lab34_report.py --run "$RUN" --figure \
    --title "LAB34 error-budget termination (far data + mpkpe/root budget, 0.5 s)"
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
  say "arm=$ARM ckpt_iter=$n w040_reps=$d"
}

cmd="$1"
case "$cmd" in
  build)  build_stage ;;
  train)  train_stage ;;
  eval)   eval_stage ;;
  audit)  audit_stage ;;
  report) report_stage ;;
  status) status_stage ;;
  *) die "用法：bash scripts/lab34_budget.sh build|train|eval|audit|report|status" ;;
esac
