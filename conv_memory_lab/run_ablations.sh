#!/usr/bin/env bash
# Run order follows the task: A0 and A4 first, then the rest.
# Usage:
#   bash run_ablations.sh phase1      # A0, A4 seed 1337
#   bash run_ablations.sh rest        # A1,A2,A3,A5,A6,A6b,A7 x seeds
#   bash run_ablations.sh all         # all of the above
#   bash run_ablations.sh tau8n       # tau upper bound 8n, seed 1337
set -euo pipefail
cd "$(dirname "$0")"
MODE="${1:-phase1}"
SEEDS="${SEEDS:-1337 1338 1339}"
PY="${PY:-python}"

phase1() {
  for s in ${SEEDS}; do
    "${PY}" train.py --config A0 --seed "${s}"
    "${PY}" train.py --config A4 --seed "${s}"
  done
}

rest() {
  for id in A1 A2 A3 A5 A6 A6b A7; do
    for s in ${SEEDS}; do
      "${PY}" train.py --config "${id}" --seed "${s}"
    done
  done
}

phaseB() {
  for id in B1 B2 B5b; do
    for s in ${SEEDS}; do
      "${PY}" train.py --config "${id}" --seed "${s}"
    done
  done
}

case "${MODE}" in
  phase1) phase1 ;;
  rest) rest ;;
  phaseB) phaseB ;;
  all)
    # Keep A0/A4 first so the decision rule can be applied before spending
    # GPU time on the remaining ablations.
    for s in ${SEEDS}; do
      "${PY}" train.py --config A0 --seed "${s}"
    done
    for s in ${SEEDS}; do
      "${PY}" train.py --config A4 --seed "${s}"
    done
    rest
    ;;
  tau8n)
    for s in ${SEEDS}; do
      "${PY}" train.py --config tau8n --seed "${s}"
    done
    ;;
  *)
    echo "unknown mode: ${MODE}" >&2
    exit 2
    ;;
esac
