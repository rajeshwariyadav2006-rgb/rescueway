#!/usr/bin/env bash
# Runs every study, in priority order, once training has finished.
# Each study writes its own JSON to research/results/ and is independent,
# so an interrupted run loses at most the study in flight.
set -uo pipefail
cd "$(dirname "$0")/.."
export SUMO_HOME=/usr/local/lib/python3.12/dist-packages/sumo
export PATH=$SUMO_HOME/bin:$PATH
export PYTHONPATH=.

echo "== waiting for training to finish =="
while ! grep -q "ALL TRAINING COMPLETE" /tmp/train_all.log 2>/dev/null; do
  if ! pgrep -f "research/train_all.py" > /dev/null; then
    echo "training process is gone; proceeding with whatever checkpoints exist"
    break
  fi
  sleep 30
done

run () {
  echo "===== $1 ====="
  date +%H:%M:%S
  python3 "research/$1" 2>&1 | grep -v "Generated \|Ambulance: \|Saved to: \|Retrying in"
  echo "----- $1 exit=$? -----"
}

run study1_flagship.py
run study3_shield.py
run study10_noise.py
run study2_domain_gap.py
run study6_aliasing.py
run study8_explainability.py
run study9_composite.py
run study4_ablation.py
run study5_architecture.py

echo "ALL STUDIES COMPLETE"
date +%H:%M:%S
