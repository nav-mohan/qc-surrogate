#!/usr/bin/env bash
#
# sweep_generated_fraction.sh
#
# Experiment: Do we need a strain-bank?
# Compare generated/bank splits (e.g., generated=50%, bank=50% vs.
# generated=100%, bank=0%) across multiple seeds to verify that performance
# differences are not due to seed randomness.
#
# Runs: python -m qcsurrogate.stage1.train runs/stage1/gen${g}_s${s} ...

set -euo pipefail

usage() {
  cat <<EOF
Usage: $(basename "$0") <g> <s1> [s2 s3 ...]

Arguments:
  g           Single float for gen_share (e.g., 0.5, 1, 1.0)
  s1 [s2...]  One or more floats for seed (e.g., 0 1 2 3 4)

Options:
  -h, --help  Show this help message and exit

Examples:
  $(basename "$0") 1 0 1 2 3 4
  $(basename "$0") 0.5 0 1 2 3 4
EOF
}

# Handle help flag or missing arguments
if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

if [[ $# -lt 2 ]]; then
  echo "Error: Expected at least 2 arguments (<g> and at least one seed <s>)." >&2
  echo >&2
  usage >&2
  exit 1
fi

g="$1"
shift
seeds=("$@")

# Validate that g and all seeds are valid numeric values (int or float)
float_re='^[0-9]+([.][0-9]+)?$'

if [[ ! "$g" =~ $float_re ]]; then
  echo "Error: gen_share 'g' must be a float, got: '$g'" >&2
  exit 1
fi

for s in "${seeds[@]}"; do
  if [[ ! "$s" =~ $float_re ]]; then
    echo "Error: seed 's' must be a float, got: '$s'" >&2
    exit 1
  fi
done

# Run training sweep across all provided seeds
for s in "${seeds[@]}"; do
  echo ">>> Running gen_share=${g}, seed=${s}"
  python -m qcsurrogate.stage1.train \
    "runs/stage1/gen${g}_s${s}_steps2M" \
    "gen_share=${g}" \
    "seed=${s}" \
    steps=2000000
done
