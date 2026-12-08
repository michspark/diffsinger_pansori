#!/usr/bin/env bash
# 하룻밤 무인 파이프라인: 00 check → 01 tokenize → 02 baseline → smoke → 03 train(wandb) → 04 generate → 05 eval → 06 synth → report
#   bash tools/l2mtx/run_night.sh [config.yaml]
# 사전 점검(역변환·smoke·합성 1개)이 실패하면 학습 전에 멈춘다.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-$HOME/venvs/pansori/bin/python}
CFG=${1:-tools/l2mtx/config.yaml}
OUT=$($PY -c "from tools.l2mtx import config as C; print(C.load('$CFG').paths.out_dir)")
EXPS=$($PY -c "from tools.l2mtx import config as C; print(' '.join(C.load('$CFG').experiments))")
mkdir -p "$OUT/logs"
L="$OUT/logs"
run() { echo "[$(date +%H:%M:%S)] $*"; "$@"; }
M="$PY -m tools.l2mtx --config $CFG"

run $M check > "$L/00_check.json"
run $M tokenize > "$L/01_tokenize.json"
$PY - "$OUT" <<'PYEOF'
import json, sys
r = json.load(open(sys.argv[1] + "/01_tokens/report.json"))
bad = r["v0"]["roundtrip_fail"] + r["v1_tps_scan"][str(r["v1"]["ticks_per_sub"])]["roundtrip_fail"]
assert bad == 0, f"역변환 실패 {bad}건 — 멈춤"
print("역변환 검증 통과")
PYEOF
run $M baseline > "$L/02_baseline.json"
for e in E1 E4; do
  run $M smoke --exp $e --steps 300 > "$L/smoke_$e.log" 2>&1
  grep -q "SMOKE PASS" "$L/smoke_$e.log" || { echo "smoke $e 실패 — 멈춤"; exit 1; }
done
echo "smoke 통과"
for e in $EXPS; do
  run $M train --exp $e > "$L/train_$e.log" 2>&1
  run $M generate --exp $e > "$L/gen_$e.log" 2>&1
done
run $M eval > "$L/05_eval.log" 2>&1
run $M synth > "$L/06_synth.log" 2>&1
run $M report > "$L/report.log" 2>&1
echo "[$(date +%H:%M:%S)] 끝: $OUT/report.md"
