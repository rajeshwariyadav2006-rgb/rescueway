#!/usr/bin/env bash
# Re-runs the three studies affected by two corrections made after the
# first pass:
#   * the Webster baseline's seconds-vs-decision-steps units bug, which
#     inflated every fixed-time phase fivefold and made that baseline a
#     strawman (studies 1 and 3 include Webster);
#   * the safety shield reading the TRUE ambulance zone rather than the
#     reported one under the GPS-noise conditions, which granted the
#     shield ground truth the rest of the pipeline does not have and made
#     its guarantee look unconditional (study 10).
# Waits for the main queue to finish so the two never contend for the
# single available core.
set -uo pipefail
cd "$(dirname "$0")/.."
export SUMO_HOME=/usr/local/lib/python3.12/dist-packages/sumo
export PATH=$SUMO_HOME/bin:$PATH
export PYTHONPATH=.

echo "== waiting for the main study queue =="
while pgrep -f "research/study[0-9]" > /dev/null; do sleep 30; done

for s in study1_flagship.py study3_shield.py study10_noise.py; do
  echo "===== rerun $s ====="; date +%H:%M:%S
  python3 "research/$s" 2>&1 | grep -v "Generated \|Ambulance: \|Saved to: \|Retrying in"
done
echo "ALL RERUNS COMPLETE"; date +%H:%M:%S
