#!/bin/bash
# Attention-guided token selection experiments (see TOKEN_SELECTION.md).
#
#     bash run_token_select.sh                 # everything (~1.5 h on an A100)
#     bash run_token_select.sh sweep           # quality + speed sweep only
#     bash run_token_select.sh breakdown       # cost breakdown only
#
# Environment overrides:
#     PYTHON=...    interpreter (default: python)
#     MACHINE=...   output folder name (default: derived from the GPU name)
#     PROMPTS=...   prompt indices (default: "0 1 2", the prompts of the main ablations)
#
# Finished (prompt, edit, method) rows are skipped on rerun, so an interrupted run can simply be restarted.
# Run it inside tmux / screen / nohup on a remote machine: it takes a while.
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
PYTHON=${PYTHON:-python}
export PYTHONPATH="$(cd .. && pwd)${PYTHONPATH:+:$PYTHONPATH}"
if [ -z "${MACHINE:-}" ]; then
  MACHINE=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1 | tr '[:upper:]' '[:lower:]' \
            | sed -e 's/nvidia//; s/geforce//; s/gpu//; s/[^a-z0-9]//g')
fi
OUT=outputs/token_select/$MACHINE
read -r -a PROMPT_IDS <<< "${PROMPTS:-0 1 2}"
# Reuse the original images of the main ablations when they are there (same prompts, same seed).
COMMON=(--text_encoders_on_cpu --orig_dirs ablation_results/a100/baseline --output_dir "$OUT" --prompts "${PROMPT_IDS[@]}")
EDITS=(0.05 0.1 0.2)
BREAKDOWN_METHODS=(dense sige_conv sige_tile2 sige_tile4 sige_tile8 tiletok2 tiletok4 tiletok8 exact
                   attn_k8 attn_k16 attn_k32 attn_k64 attn_k128 random_k32 random_k64 near_k32 near_k64)

run_sweep() {
  "$PYTHON" -u token_select.py --edit_ratios "${EDITS[@]}" "${COMMON[@]}"
}

run_breakdown() {
  "$PYTHON" -u token_select.py --breakdown --edit_ratios "${EDITS[@]}" --breakdown_methods "${BREAKDOWN_METHODS[@]}" \
    "${COMMON[@]}"
  "$PYTHON" -u dump_selection.py --prompts "${PROMPT_IDS[@]}" --edit_ratios "${EDITS[@]}" --k 64 --output_dir "$OUT"
}

if [ $# -eq 0 ]; then set -- sweep breakdown; fi
for step in "$@"; do
  case "$step" in
    sweep) run_sweep ;;
    breakdown) run_breakdown ;;
    *) echo "Unknown step '$step' (choose from: sweep breakdown)" >&2; exit 2 ;;
  esac
done
echo "Done: results in $OUT. Tables / figures:"
echo "  python make_token_tables.py $OUT && python make_token_figures.py $OUT"
