#!/usr/bin/env bash
# Last driver in the chain: waits for every other driver and study, then
# runs the demand-regime generalisation study. Sequential for the same
# TraCI-port reason documented in run_remaining.sh.
set -uo pipefail
cd "$(dirname "$0")/.."
export SUMO_HOME=/usr/local/lib/python3.12/dist-packages/sumo
export PATH=$SUMO_HOME/bin:$PATH
export PYTHONPATH=.
while pgrep -f "rerun_fixed.sh" > /dev/null \
   || pgrep -f "run_remaining.sh" > /dev/null \
   || pgrep -f "research/study" > /dev/null; do
  sleep 30
done
echo "===== study11_demand.py ====="; date +%H:%M:%S
python3 research/study11_demand.py 2>&1 | grep -v "Generated \|Ambulance: \|Saved to: \|Retrying in"
echo "ALL DONE"; date +%H:%M:%S
