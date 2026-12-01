#!/usr/bin/env bash
# Single sequential driver for every study that has not yet produced a
# result file. Studies 1, 3 and 10 are already complete with the Webster
# units fix and the shield-perception fix applied, so they are skipped.
#
# Sequential, not parallel: only one core is available, and every SUMO
# study binds a TraCI port, so overlapping runs both contend for CPU and
# risk port collisions. Each study writes its own JSON, so an interrupted
# run loses at most the study in flight, and re-running this script
# resumes from wherever it stopped.
set -uo pipefail
cd "$(dirname "$0")/.."
export SUMO_HOME=/usr/local/lib/python3.12/dist-packages/sumo
export PATH=$SUMO_HOME/bin:$PATH
export PYTHONPATH=.

run_if_missing () {
  local script=$1 result=$2
  if [ -f "research/results/$result" ]; then
    echo "skip $script ($result exists)"
    return
  fi
  echo "===== $script ====="; date +%H:%M:%S
  python3 "research/$script" 2>&1 | grep -v "Generated \|Ambulance: \|Saved to: \|Retrying in"
  echo "----- $script done -----"
}

run_if_missing study6_aliasing.py        study6_aliasing.json
run_if_missing study8_explainability.py  study8_explainability.json
run_if_missing study9_composite.py       study9_composite.json
run_if_missing study2_domain_gap.py      study2_domain_gap.json
run_if_missing study4_ablation.py        study4_ablation.json
run_if_missing study5_architecture.py    study5_architecture.json

echo "ALL REMAINING STUDIES COMPLETE"; date +%H:%M:%S
