#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
ARTICLE_DIR="$ROOT_DIR/tests/elastic_kim_2d_py/article"
RESEARCH_SCRIPT="$ARTICLE_DIR/test_research_lamb_wave_highorder_mesh_k.py"
SWEEP_ROOT="$ARTICLE_DIR/research_lamb_wave_highorder_mesh_k_sweep"
RUN_TAG="${1:-$(date +%Y%m%d_%H%M%S)}"
RUNS_DIR="$SWEEP_ROOT/runs_${RUN_TAG}"

KIM_VALUES=(0 1)
N_VALUES=(12 6 4 3 2 1)

mkdir -p "$RUNS_DIR"

echo "[sweep] root: $ROOT_DIR"
echo "[sweep] article dir: $ARTICLE_DIR"
echo "[sweep] runs dir: $RUNS_DIR"
echo "[sweep] script: $RESEARCH_SCRIPT"

for n in "${N_VALUES[@]}"; do
  for kim in "${KIM_VALUES[@]}"; do
    cfg_name="kim${kim}_n${n}"
    cfg_dir="$RUNS_DIR/$cfg_name"
    out_dir="$ARTICLE_DIR/research_lamb_wave_highorder_mesh_${n}_${kim}"
    echo "[sweep] run $cfg_name"

    if [[ -d "$out_dir" ]]; then
      echo "Output directory already exists before run: $out_dir" >&2
      echo "Move/remove it manually, then rerun the sweep." >&2
      exit 1
    fi

    MPLBACKEND=Agg python "$RESEARCH_SCRIPT" --kim "$kim" --n "$n"

    if [[ ! -d "$out_dir" ]]; then
      echo "Expected output dir not found after run: $out_dir" >&2
      exit 1
    fi

    mv "$out_dir" "$cfg_dir"
    echo "[sweep] saved -> $cfg_dir"
  done
done

echo "[sweep] done. All configurations saved in: $RUNS_DIR"
