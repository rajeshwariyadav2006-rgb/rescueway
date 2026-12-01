#!/usr/bin/env bash
# Runs the remaining studies, strictly after any other driver has
# finished.
#
# Two SUMO instances started concurrently contend for the same default
# TraCI port, and the loser dies without a useful error — which is what
# killed the first attempt at study 2. Nothing in this project may run
# two SUMO-backed studies at once, so this driver blocks on every other
# driver and every study process before starting, and runs its own
# studies one at a time.
set -uo pipefail
cd "$(dirname "$0")/.."
export SUMO_HOME=/usr/local/lib/python3.12/dist-packages/sumo
export PATH=$SUMO_HOME/bin:$PATH
export PYTHONPATH=.

echo "== waiting for any other driver or study to finish =="
while pgrep -f "rerun_fixed.sh" > /dev/null \
   || pgrep -f "run_studies.sh"  > /dev/null \
   || pgrep -f "research/study"  > /dev/null; do
  sleep 30
done
echo "== clear, starting =="

run () {
  echo "===== $1 ====="; date +%H:%M:%S
  python3 "research/$1" 2>&1 | grep -v "Generated \|Ambulance: \|Saved to: \|Retrying in"
  echo "----- $1 finished -----"
}

run study2_domain_gap.py
run study6_aliasing.py
run study8_explainability.py
run study9_composite.py
run study4_ablation.py
run study5_architecture.py

echo "ALL REMAINING STUDIES COMPLETE"; date +%H:%M:%S
