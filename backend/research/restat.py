"""
Recompute every study's statistical family from its stored raw per-seed
data, using the corrected test battery.

This exists because of a bug found in evaluation/statistical_analysis.py
after the first pass of studies had already run: a comparison in which
every paired difference is exactly zero produced a NaN t-statistic, and
NaN then propagated through the multiple-comparison correction to yield
an adjusted p-value of 0.0 and a "significant" verdict. In this project's
own output that happened to a pair of identical 100%-accuracy vectors —
the strongest possible claim from the weakest possible evidence, and
exactly the kind of error that a table of stars makes invisible.

Because every study serialises its raw per-seed arrays alongside its
summary, the fix does not require re-running a single simulation: the
tests are recomputed from the same numbers the original run produced.
That is the practical argument for always storing raw data, and it is
why these files do so.
"""

import json
import os
import sys

_BACKEND = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _BACKEND)

from research.stats_util import compare, family  # noqa: E402

RES = os.path.join(_BACKEND, "research", "results")


def restat_flagship():
    path = os.path.join(RES, "study1_flagship.json")
    d = json.load(open(path))
    raw, oracles = d["raw"], set(d["oracle_controllers"])
    ref = "DQN + Shield"
    fams = {}
    for metric in ("emerg_acc", "amb_delay"):
        comps = [
            c
            for label in raw
            if label != ref and label not in oracles
            for c in [compare(ref, raw[ref][metric], label, raw[label][metric], metric)]
            if c
        ]
        fams[metric] = family(comps, method="holm")
    d["confirmatory_family"] = fams
    d["restat"] = "recomputed with corrected degenerate-comparison handling"
    json.dump(d, open(path, "w"), indent=2)
    return "study1_flagship.json"


def restat_shield():
    path = os.path.join(RES, "study3_shield.json")
    d = json.load(open(path))
    raw = d["raw"]
    labels = [k for k in raw if not k.endswith("+ Shield")]
    cong, emer = [], []
    for label in labels:
        if label == "DQN":
            continue
        for metric, bucket in (
            ("avg_queue", cong),
            ("reward", cong),
            ("emerg_acc", emer),
            ("amb_delay", emer),
        ):
            c = compare(
                "DQN + Shield",
                raw["DQN + Shield"][metric],
                f"{label} + Shield",
                raw[f"{label} + Shield"][metric],
                metric,
            )
            if c:
                bucket.append(c)
    d["shielded_congestion_family_holm"] = family(cong, method="holm")
    d["shielded_emergency_family_holm"] = family(emer, method="holm")
    d["restat"] = "recomputed with corrected degenerate-comparison handling"
    json.dump(d, open(path, "w"), indent=2)
    return "study3_shield.json"


def restat_noise():
    path = os.path.join(RES, "study10_noise.json")
    d = json.load(open(path))
    raw = d["raw"]
    regimes = [r for r in d["horizontal_error_sigma_m"]]
    controllers = sorted({k.split("|", 1)[1] for k in raw})
    comps = []
    for regime in regimes:
        for label in controllers:
            c = compare(
                f"clean|{label}",
                raw[f"clean|{label}"]["emerg_acc"],
                f"{regime}|{label}",
                raw[f"{regime}|{label}"]["emerg_acc"],
                "emerg_acc",
            )
            if c:
                comps.append(c)
    d["degradation_family_bh"] = family(comps, method="bh")
    d["restat"] = "recomputed with corrected degenerate-comparison handling"
    json.dump(d, open(path, "w"), indent=2)
    return "study10_noise.json"


def main():
    for fn in (restat_flagship, restat_shield, restat_noise):
        try:
            print("rewrote", fn())
        except FileNotFoundError as e:
            print("skip:", e)


if __name__ == "__main__":
    main()
