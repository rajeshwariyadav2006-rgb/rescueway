"""
Emit a single LaTeX file of \newcommand macros holding every number the
paper quotes, read straight from research/results/.

The paper never hard-codes a figure: it says \RWflagshipDQNacc, and this
script defines that macro from the JSON. If a study is re-run, the paper
changes with it, and a number that appears in the paper but not in a
result file cannot exist.
"""
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
OUT = os.path.join(HERE, "tables", "macros.tex")
os.makedirs(os.path.dirname(OUT), exist_ok=True)

lines = []


def load(name):
    p = os.path.join(RES, name)
    return json.load(open(p)) if os.path.exists(p) else None


def mac(name, value):
    # LaTeX control sequences may contain letters only, so metric names
    # like "amb_delay" have to be flattened before they become macros.
    safe = re.sub(r"[^A-Za-z]", "", name)
    lines.append(f"\\newcommand{{\\RW{safe}}}{{{value}}}")


def f(x, nd=1):
    return f"{x:.{nd}f}"


# ── flagship ─────────────────────────────────────────────────────────
d = load("study1_flagship.json")
if d:
    s = d["summary"]
    mac("Nseeds", d["n_seeds"])
    for key, tag in [("DQN + Shield", "DQNshield"), ("DQN (raw)", "DQNraw"),
                     ("Q-Learning (raw)", "Qraw"), ("Rule-Based (oracle)", "Oracle"),
                     ("Max-Pressure [external]", "MP"), ("SOTL [external]", "SOTL"),
                     ("Webster [fixed-time]", "Webster"), ("Fixed-Timer", "Fixed")]:
        if key in s:
            mac(f"{tag}acc", f(s[key]["emerg_acc"]["mean"]))
            mac(f"{tag}delay", f(s[key]["amb_delay"]["mean"], 2))
            mac(f"{tag}queue", f(s[key]["avg_queue"]["mean"]))
            mac(f"{tag}reward", f(s[key]["reward"]["mean"], 0))

# ── shield decomposition ─────────────────────────────────────────────
d = load("study3_shield.json")
if d:
    s = d["summary"]
    for key, tag in [("DQN + Shield", "shDQN"), ("Random + Shield", "shRandom"),
                     ("Max-Pressure + Shield", "shMP"), ("Webster + Shield", "shWebster"),
                     ("Q-Learning + Shield", "shQ"),
                     ("Fixed-Timer + Shield", "shFixed")]:
        if key in s:
            mac(f"{tag}override", f(s[key]["shield_rate"]["mean"]))
            mac(f"{tag}queue", f(s[key]["avg_queue"]["mean"]))
            mac(f"{tag}reward", f(s[key]["reward"]["mean"], 0))
    for c in d.get("shielded_congestion_family_holm", []):
        if c["controller_b"] == "Random + Shield" and c["metric"] == "avg_queue":
            mac("shieldQueueD", f(abs(c["effect_size"]["cohens_d"]), 2))

# ── domain gap ───────────────────────────────────────────────────────
d = load("study2_domain_gap.json")
if d:
    for k, v in d["gaps"].items():
        tag = k.replace("|", "").replace("_", "")
        mac(f"gap{tag}", f(v["sumo_minus_simple_pp"]))
        if v.get("paired"):
            mac(f"gap{tag}P", f(v["paired"]["primary"]["p_value"], 3))
    m = d["matrix"]
    for k, tag in [("dqn|train=mixed|eval=sumo", "dqnMixedSumo"),
                   ("dqn|train=sumo|eval=simple", "dqnSumoSimple"),
                   ("tabular|train=simple|eval=sumo", "tabSimpleSumo"),
                   ("tabular|train=sumo|eval=sumo", "tabSumoSumo"),
                   ("tabular|train=simple|eval=simple", "tabSimpleSimple")]:
        if k in m:
            mac(f"{tag}acc", f(m[k]["emerg_acc"]["mean"]))

# ── ablation ─────────────────────────────────────────────────────────
d = load("study4_ablation.json")
if d:
    mac("ablN", d["n_pairs"])
    for c in d["family_holm"]:
        t = c["metric"]
        mac(f"abl{t}P", f(c["primary"]["p_value_holm_adjusted"], 3))
        mac(f"abl{t}D", f(c["effect_size"]["cohens_d"], 2))
        mac(f"abl{t}Pow", f(c["power_analysis"]["achieved_power"], 2))
        mac(f"abl{t}Base", f(c["mean_a"], 2))
        mac(f"abl{t}Abl", f(c["mean_b"], 2))

# ── architecture ─────────────────────────────────────────────────────
d = load("study5_architecture.json")
if d:
    mac("archN", len(d["train_seeds"]))
    for m, v in d["variance_tests"].items():
        mac(f"arch{m}StdBase", f(v["std_baseline"], 1))
        mac(f"arch{m}StdVar", f(v["std_dueling_per"], 1))
        mac(f"arch{m}Levene", f(v["levene_p"], 3))
        mac(f"arch{m}Ratio", f(v["variance_ratio_baseline_over_variant"], 2))

# ── aliasing ─────────────────────────────────────────────────────────
d = load("study6_aliasing.json")
if d:
    mac("aliasRate", f(d["aliasing_rate_pct"], 2))
    mac("aliasOccupancy", f(d["state_occupancy_pct"], 1))
    mac("aliasVisited", d["states_visited"])
    mac("aliasConflictCells", f(d["cells_with_conflicting_actions_pct"], 1))
    mac("aliasAgreement", f(d["tabular_vs_dqn_action_agreement_pct"], 1))

# ── firmware ─────────────────────────────────────────────────────────
d = load("study7_firmware.json")
if d:
    mac("fwFlash", d["flash_bytes"])
    mac("fwFlashPct", f(100 * d["flash_bytes"] / d["flash_capacity_bytes"], 1))
    mac("fwSram", d["sram_bytes"])
    mac("fwSramPct", f(100 * d["sram_bytes"] / d["sram_capacity_bytes"], 1))
    mac("fwWarnings", d["compiler_warnings"])

# ── explainability ───────────────────────────────────────────────────
d = load("study8_explainability.json")
if d:
    mac("explRho", f(d["spearman_saliency_vs_true_ablation"], 3))
    mac("explP", f(d["spearman_p"], 3))
    mac("explArea", f(d["normalised_area_between_curves"], 3))

# ── composite ────────────────────────────────────────────────────────
d = load("study9_composite.json")
if d:
    mac("compTopOne", f(100 * d["p_top1_matches_hand_weights"], 1))
    mac("compFull", f(100 * d["p_full_ranking_matches_hand_weights"], 1))
    mac("compDraws", d["n_weight_draws"])

# ── noise ────────────────────────────────────────────────────────────
d = load("study10_noise.json")
if d:
    p = d["derived_misclassification_probability"]
    mac("noiseDenseP", f(p["dense_urban"], 3))
    mac("noiseDeepP", f(p["deep_urban_canyon"], 3))
    s = d["summary"]
    mac("noiseDenseShieldAcc", f(s["dense_urban|DQN + Shield"]["emerg_acc"]["mean"]))
    mac("noiseDeepShieldAcc", f(s["deep_urban_canyon|DQN + Shield"]["emerg_acc"]["mean"]))
    mac("noiseDeepShieldDelay", f(s["deep_urban_canyon|DQN + Shield"]["amb_delay"]["mean"], 1))

# ── demand generalisation ────────────────────────────────────────────
d = load("study11_demand.json")
if d:
    mac("demandPatterns", ", ".join(d["patterns"]))

with open(OUT, "w") as fh:
    fh.write("% Auto-generated by research/make_macros.py -- do not edit.\n")
    fh.write("\n".join(lines) + "\n")
print(f"wrote {OUT} with {len(lines)} macros")
