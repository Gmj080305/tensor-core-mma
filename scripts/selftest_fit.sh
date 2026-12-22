#!/usr/bin/env bash
# Self-test of the GPU characterisation pipeline without a GPU:
# generate probes, produce a fake "GPU" dump from a planted, non-default model
# configuration, and check that `tcmma fit` recovers exactly that configuration.
# This proves the probe families can tell the hypotheses apart.
set -euo pipefail
cd "$(dirname "$0")/.."
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
CLI=model/build/tcmma
[ -x "$CLI" ] || { echo "build the model first (make model)"; exit 1; }

# The generator must work for any seed, not only the default one.
for seed in 2 3 4 5 6; do
  python3 cuda/probes/gen_probes.py --out "$TMP/seeds" --seed "$seed" >/dev/null ||
    { echo "FAIL probe generation with seed $seed"; exit 1; }
done
echo "PASS probe generation with seeds 2-6"

python3 cuda/probes/gen_probes.py --out "$TMP" --random-tiles 20 --extra >/dev/null
status=0
# Every configuration with 0 mismatches must be the planted one. `hidden` names
# a setting that cannot be observed in this run; it is ignored in the comparison:
#   fp16:      sixteen FP16 products add less than 2^36, but the largest FP32
#              c needs 2^104 more to reach 2^128, so nothing overflows and
#              overflow_to_inf has no effect. The exception is trunc=floor, which
#              rounds each small negative term away from zero (overflow_limit).
#   round=rne: rounds to infinity on overflow whatever overflow_to_inf says.
check() {  # fmt, planted settings...
  local fmt="$1"; shift
  local hidden="none"
  if [[ " $* " == *" round=rne "* ]] || { [ "$fmt" = fp16 ] && [[ " $* " != *" trunc=floor "* ]]; }; then
    hidden="overflow_to_inf"
  fi
  "$CLI" eval --in "$TMP/$fmt.bin" --out "$TMP/$fmt.fake.out" "$@" >/dev/null
  local exact
  exact="$("$CLI" fit --in "$TMP/$fmt.bin" --gpu "$TMP/$fmt.fake.out" --top 432 |
    awk '/^ *[0-9]+ +0 +block_k/' | sed -E "s/^ *[0-9]+ +0 +//; s/ $hidden=[01]//" | sort -u)"
  local ok=1
  [ "$(grep -c . <<<"$exact")" -eq 1 ] || ok=0
  for kv in "$@"; do
    [ "${kv%%=*}" = "$hidden" ] || [[ " $exact " == *" $kv "* ]] || ok=0
  done
  local note=""
  [ "$hidden" = none ] || note=" ($hidden not observable)"
  if [ $ok -eq 1 ]; then echo "PASS $fmt planted [$*]$note"; else echo "FAIL $fmt planted [$*] -> $exact"; status=1; fi
}
check fp16 block_k=8 align_frac=24
check fp16 block_k=4 align_frac=25 round=rne
check fp16 align_ref=actual trunc=floor
check fp16 trunc=floor overflow_to_inf=0
check bf16 block_k=8 align_frac=24
check bf16 zero_in_emax=1 align_frac=26
check bf16 overflow_to_inf=0 block_k=16
exit $status
