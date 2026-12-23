#!/bin/bash
set -euo pipefail
: "${JTT:?}" "${WORK:?}" "${PYJ:?}" "${PYD:?}" "${MF:?}"
D=${MM_DATA:-$WORK/data/mammalmotion}
export MAMMALMOTION_INPUTS=${MAMMALMOTION_INPUTS:-$D/inputs}
IN=$MAMMALMOTION_INPUTS; N=${MM_WORKERS:-32}; KIT=$JTT/mammalmotion; L=$D/logs
MFEX=$D/mf_examples; EXPORT=$D/jtt_export; IDX=$D/jtt_eval_index; PACK=$D/eval_pack
mkdir -p "$L" "$D/lists"
fail() { echo "CHECK FAILED: $*"; exit 1; }
echo "host=$(hostname) inputs=$IN out=$D code=$(git -C "$JTT" rev-parse --short HEAD) start=$(date -Is)"
n=$(ls "$IN/mammalnet_videos/full_videos" | wc -l); echo "videos: $n"; [ "$n" -ge 471 ] || fail "fewer than 471 videos"

echo "== 1. evaluation examples (MF format) $(date +%T)"
cd "$KIT"
"$PYD" tools/build_from_list.py --list eval_windows_v1.jsonl --inputs_root "$IN" --out_dir "$MFEX" --workers "$N" \
  2>&1 | tee "$L/build_from_list.log" | tail -3
grep -q "summary: exact 1467 / within_tolerance 0 / mismatch 0 / error 0" "$L/build_from_list.log" \
  || fail "not 1467 exact: see $L/build_from_list.log"

echo "== 2. JtT windows of the evaluation videos $(date +%T)"
"$PYD" -c "import json, sys; print('\n'.join(sorted({json.loads(l)['video_id'] for l in open(sys.argv[1])})))" \
  eval_windows_v1.jsonl > "$D/lists/eval_video_ids.txt"
[ "$(wc -l < "$D/lists/eval_video_ids.txt")" -eq 471 ] || fail "471 evaluation videos"
cd "$MF/tools"
"$PYD" build_jtt_mammalmotion.py --split validation --out_root "$EXPORT" --video_dir "$IN/mammalnet_videos/full_videos" \
  --ids "$D/lists/eval_video_ids.txt" --workers "$N" 2>&1 | tee "$L/build_jtt_validation.log" | tail -2
grep -q "validation: 471 videos, 1221 chunks" "$L/build_jtt_validation.log" || fail "471 videos, 1221 chunks"
grep -q "video status {'ok': 471}" "$L/build_jtt_validation.log" || fail "video status"

echo "== 3. check the windows against the examples; JtT evaluation index $(date +%T)"
"$PYD" "$MF/tools/verify_jtt_mammalmotion.py" --jtt_root "$EXPORT" --splits --eval_dirs "$MFEX/all_species" "$MFEX/panthera" \
  --workers "$N" 2>&1 | tee "$L/verify_eval.log" | grep -E "PASS|FAIL"
grep -q "ALL PASS" "$L/verify_eval.log" || fail "verify_jtt_mammalmotion.py"
cd "$KIT"
"$PYD" tools/write_jtt_eval_index.py --list eval_windows_v1.jsonl --out_dir "$IDX" --jtt_root "$EXPORT" \
  --mf_examples "$MFEX" --report "$L/jtt_index_report.json" 2>&1 | tee "$L/jtt_index.log" | tail -1
sha256sum "$IDX/all_species.jsonl" "$IDX/panthera.jsonl" | tee "$L/jtt_index.sha256"
grep -q f652dcfc1402ac625525ff03f8fdd28d3904800013fb3a8024133c70fa318390 "$L/jtt_index.sha256" || fail "all_species.jsonl sha256"
grep -q 9c807e75a8ef4da3f80da338f8bb7943e294f6bb9ce16fd17dfd4d115936dbbe "$L/jtt_index.sha256" || fail "panthera.jsonl sha256"

echo "== 4. evaluation pack $(date +%T)"
cd "$JTT"
"$PYJ" eval_mammalmotion.py pack --dataset_root "$EXPORT" --eval_index_dir "$IDX" --out "$PACK" \
  2>&1 | tee "$L/pack.log" | tail -1
n=$(ls "$PACK/validation/query_frame-00" | wc -l); echo "pack windows: $n"; [ "$n" -eq 1464 ] || fail "1464 pack windows"
echo "WINDOWS OK end=$(date -Is)"
