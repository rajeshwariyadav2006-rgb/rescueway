"""
Render every study's JSON output into the LaTeX table bodies used by the
paper, so that no number is ever transcribed by hand.

Running this is the last step of the pipeline: if a study is re-run, the
tables change automatically, and a number that appears in the paper but
not in results/ is impossible by construction.
"""

import json
import os
import sys

_BACKEND = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(_BACKEND, "research", "results")
OUT = os.path.join(_BACKEND, "research", "tables")
os.makedirs(OUT, exist_ok=True)


def load(name):
    p = os.path.join(RES, name)
    if not os.path.exists(p):
        print(f"  (missing {name})")
        return None
    with open(p) as f:
        return json.load(f)


def fmt(x, nd=1):
    if x is None:
        return "--"
    try:
        if x != x:  # NaN
            return "--"
    except TypeError:
        return "--"
    return f"{x:.{nd}f}"


def write(name, text):
    # The row builders below are written with doubled backslashes so that
    # they survive f-string escaping; collapse them here so the emitted
    # file contains real LaTeX control sequences (\pm, \\) rather than
    # escaped ones, which TeX would read as line breaks.
    text = text.replace("\\\\\\\\", "\\\\").replace("\\\\pm", "\\pm")
    path = os.path.join(OUT, name)
    with open(path, "w") as f:
        f.write(text)
    print(f"  wrote tables/{name}")


def table_flagship():
    d = load("study1_flagship.json")
    if not d:
        return
    order = [
        "Fixed-Timer",
        "Random",
        "Webster [fixed-time]",
        "SOTL [external]",
        "Max-Pressure [external]",
        "Q-Learning (raw)",
        "Q-Learning-mixed (raw)",
        "DQN (raw)",
        "DQN-mixed (raw)",
        "Q-Learning + Shield",
        "DQN + Shield",
        "Rule-Based (oracle)",
    ]
    # Compact display names: the table sits in a single IEEE column, so
    # the qualifiers move to the caption and footnotes.
    short = {
        "Webster [fixed-time]": "Webster$^{\\dagger}$",
        "SOTL [external]": "SOTL$^{\\dagger}$",
        "Max-Pressure [external]": "Max-Pressure$^{\\dagger}$",
        "Q-Learning (raw)": "Q-Learning",
        "Q-Learning-mixed (raw)": "Q-Learning (mixed)",
        "DQN (raw)": "DQN",
        "DQN-mixed (raw)": "DQN (mixed)",
        "Q-Learning + Shield": "Q-Learning+Shield",
        "DQN + Shield": "DQN+Shield",
        "Rule-Based (oracle)": "Rule-Based$^{\\ast}$",
    }
    lines = []
    for c in order:
        if c not in d["summary"]:
            continue
        s = d["summary"][c]
        name = short.get(c, c)
        lines.append(
            f"{name} & {fmt(s['emerg_acc']['mean'])}$\\pm${fmt(s['emerg_acc']['std'])} & "
            f"{fmt(s['amb_delay']['mean'], 2)} & {fmt(s['stop_rate']['mean'])} & "
            f"{fmt(s['avg_queue']['mean'])} & {fmt(s['reward']['mean'], 0)} \\\\"
        )
    write("flagship.tex", "\n".join(lines) + "\n")

    fam = []
    for metric, comps in d["confirmatory_family"].items():
        for c in comps:
            fam.append(
                f"{c['controller_b']} & {metric} & {fmt(c['mean_difference'], 2)} & "
                f"{c['primary']['p_value_holm_adjusted']:.4f} & "
                f"{fmt(c['effect_size']['cohens_d'], 2)} & "
                f"{fmt(c['power_analysis']['achieved_power'], 2)} \\\\"
            )
    write("flagship_stats.tex", "\n".join(fam) + "\n")


def table_shield():
    d = load("study3_shield.json")
    if not d:
        return
    bases = ["Random", "Fixed-Timer", "Webster", "Max-Pressure", "Q-Learning", "DQN"]
    lines = []
    for b in bases:
        raw, sh = d["summary"].get(b), d["summary"].get(f"{b} + Shield")
        if not raw or not sh:
            continue
        lines.append(
            f"{b} & {fmt(raw['emerg_acc']['mean'])} & {fmt(sh['emerg_acc']['mean'])} & "
            f"{fmt(raw['amb_delay']['mean'], 2)} & {fmt(sh['amb_delay']['mean'], 2)} & "
            f"{fmt(sh['shield_rate']['mean'])} & {fmt(sh['avg_queue']['mean'])} & "
            f"{fmt(sh['reward']['mean'], 0)} \\\\"
        )
    write("shield.tex", "\n".join(lines) + "\n")


def table_domain():
    d = load("study2_domain_gap.json")
    if not d:
        return
    lines = []
    for agent in ("tabular", "dqn"):
        for tr in ("simple", "sumo", "mixed"):
            row = [agent.upper() if agent == "dqn" else "Q-Learning", tr]
            cells = []
            for ev in ("simple", "sumo"):
                m = d["matrix"].get(f"{agent}|train={tr}|eval={ev}")
                cells.append(fmt(m["emerg_acc"]["mean"]) if m else "--")
            gap = d["gaps"].get(f"{agent}|{tr}", {})
            lines.append(
                f"{row[0]} & {row[1]} & {cells[0]} & {cells[1]} & "
                f"{fmt(gap.get('sumo_minus_simple_pp'))} \\\\"
            )
    write("domain.tex", "\n".join(lines) + "\n")


def table_ablation():
    d = load("study4_ablation.json")
    if not d:
        return
    lines = []
    for c in d["family_holm"]:
        lines.append(
            f"{c['metric']} & {fmt(c['mean_a'], 3)} & {fmt(c['mean_b'], 3)} & "
            f"{c['primary']['p_value_holm_adjusted']:.4f} & "
            f"{fmt(c['effect_size']['cohens_d'], 2)} & "
            f"{fmt(c['power_analysis']['achieved_power'], 2)} \\\\"
        )
    write("ablation.tex", "\n".join(lines) + "\n")


def table_architecture():
    d = load("study5_architecture.json")
    if not d:
        return
    lines = []
    for m, v in d["variance_tests"].items():
        lines.append(
            f"{m} & {fmt(v['std_baseline'], 2)} & {fmt(v['std_dueling_per'], 2)} & "
            f"{fmt(v['variance_ratio_baseline_over_variant'], 2)} & "
            f"{v['levene_p']:.4f} & {v['bartlett_p']:.4f} \\\\"
        )
    write("architecture.tex", "\n".join(lines) + "\n")


def table_noise():
    d = load("study10_noise.json")
    if not d:
        return
    regimes = ["clean", "light_urban", "dense_urban", "deep_urban_canyon"]
    labels = ["DQN + Shield", "Q-Learning + Shield", "DQN (raw)", "Max-Pressure"]
    lines = []
    for r in regimes:
        p = d["derived_misclassification_probability"].get(r, 0.0)
        cells = []
        for lb in labels:
            s = d["summary"].get(f"{r}|{lb}")
            cells.append(fmt(s["emerg_acc"]["mean"]) if s else "--")
        lines.append(f"{r.replace('_', ' ')} & {p:.3f} & " + " & ".join(cells) + " \\\\")
    write("noise.tex", "\n".join(lines) + "\n")


def facts():
    """Every scalar the prose quotes, in one file, generated."""
    out = {}
    for name, key in [
        ("study1_flagship.json", "flagship"),
        ("study6_aliasing.json", "aliasing"),
        ("study7_firmware.json", "firmware"),
        ("study8_explainability.json", "explain"),
        ("study9_composite.json", "composite"),
        ("study10_noise.json", "noise"),
    ]:
        d = load(name)
        if d:
            out[key] = d
    with open(os.path.join(OUT, "facts.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("  wrote tables/facts.json")


if __name__ == "__main__":
    print("rendering tables from", RES)
    for fn in (
        table_flagship,
        table_shield,
        table_domain,
        table_ablation,
        table_architecture,
        table_noise,
        facts,
    ):
        try:
            fn()
        except Exception as e:  # a missing study must not block the rest
            print(f"  {fn.__name__} failed: {e}", file=sys.stderr)
