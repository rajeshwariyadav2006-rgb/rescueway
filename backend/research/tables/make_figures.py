"""
Render every figure in the paper directly from the study JSON, for the
same reason render_tables.py exists: a figure that cannot be regenerated
from results/ is a figure nobody can check.
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(os.path.dirname(HERE), "results")
OUT = os.path.join(HERE, "figs")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update(
    {
        "font.size": 8,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "figure.dpi": 200,
        "savefig.bbox": "tight",
    }
)

TEAL, ORANGE, GREY = "#1b6b6b", "#d1791f", "#888888"


def load(name):
    p = os.path.join(RES, name)
    return json.load(open(p)) if os.path.exists(p) else None


def fig_flagship():
    d = load("study1_flagship.json")
    if not d:
        return
    oracle = set(d["oracle_controllers"])
    order = [
        "Webster [fixed-time]",
        "Fixed-Timer",
        "Random",
        "SOTL [external]",
        "Max-Pressure [external]",
        "Q-Learning (raw)",
        "DQN (raw)",
        "DQN + Shield",
        "Rule-Based (oracle)",
    ]
    labels = [c for c in order if c in d["summary"]]
    short = [
        c.replace(" [external]", "")
        .replace(" [fixed-time]", "")
        .replace(" (raw)", "")
        .replace("Rule-Based (oracle)", "Oracle")
        for c in labels
    ]
    acc = [d["summary"][c]["emerg_acc"]["mean"] for c in labels]
    accsd = [d["summary"][c]["emerg_acc"]["std"] for c in labels]
    dly = [d["summary"][c]["amb_delay"]["mean"] for c in labels]
    dlysd = [d["summary"][c]["amb_delay"]["std"] for c in labels]
    colours = [ORANGE if c in oracle else TEAL for c in labels]

    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.3))
    x = np.arange(len(labels))
    ax[0].bar(x, acc, yerr=accsd, color=colours, capsize=2)
    ax[0].set_ylabel("Emergency accuracy (\\%)")
    ax[1].bar(x, dly, yerr=dlysd, color=colours, capsize=2)
    ax[1].set_ylabel("Ambulance delay (s)")
    for a in ax:
        a.set_xticks(x)
        a.set_xticklabels(short, rotation=40, ha="right", fontsize=6.5)
    fig.savefig(os.path.join(OUT, "flagship.pdf"))
    plt.close(fig)


def fig_shield():
    d = load("study3_shield.json")
    if not d:
        return
    policies = ["Random", "Fixed-Timer", "Webster", "Max-Pressure", "Q-Learning", "DQN"]
    policies = [p for p in policies if f"{p} + Shield" in d["summary"]]
    override = [d["summary"][f"{p} + Shield"]["shield_rate"]["mean"] for p in policies]
    queue = [d["summary"][f"{p} + Shield"]["avg_queue"]["mean"] for p in policies]
    qsd = [d["summary"][f"{p} + Shield"]["avg_queue"]["std"] for p in policies]

    fig, ax1 = plt.subplots(figsize=(3.4, 2.2))
    x = np.arange(len(policies))
    ax1.bar(x, override, color=TEAL, alpha=0.85)
    ax1.set_ylabel("Shield override rate (\\%)", color=TEAL)
    ax1.tick_params(axis="y", labelcolor=TEAL)
    ax1.set_xticks(x)
    ax1.set_xticklabels(policies, rotation=40, ha="right", fontsize=6.5)
    ax2 = ax1.twinx()
    ax2.errorbar(x, queue, yerr=qsd, color=ORANGE, marker="o", ms=3, lw=1.2, capsize=2, ls="--")
    ax2.set_ylabel("Mean queue (veh)", color=ORANGE)
    ax2.tick_params(axis="y", labelcolor=ORANGE)
    ax2.grid(False)
    fig.savefig(os.path.join(OUT, "shield.pdf"))
    plt.close(fig)


def fig_noise():
    d = load("study10_noise.json")
    if not d:
        return
    p = d["derived_misclassification_probability"]
    regimes = ["clean", "light_urban", "dense_urban", "deep_urban_canyon"]
    regimes = [r for r in regimes if f"{r}|DQN + Shield" in d["summary"]]
    xs = [p[r] for r in regimes]
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    for label, colour, marker in [
        ("DQN + Shield", TEAL, "o"),
        ("DQN (raw)", ORANGE, "s"),
        ("Q-Learning + Shield", GREY, "^"),
    ]:
        key = [f"{r}|{label}" for r in regimes]
        if not all(k in d["summary"] for k in key):
            continue
        ys = [d["summary"][k]["emerg_acc"]["mean"] for k in key]
        es = [d["summary"][k]["emerg_acc"]["std"] for k in key]
        ax.errorbar(
            xs, ys, yerr=es, label=label, color=colour, marker=marker, ms=3.5, lw=1.3, capsize=2
        )
    ax.set_xlabel("Zone-misclassification probability")
    ax.set_ylabel("Emergency accuracy (\\%)")
    ax.set_ylim(0, 105)
    ax.legend(fontsize=6.5, loc="lower left")
    fig.savefig(os.path.join(OUT, "noise.pdf"))
    plt.close(fig)


def fig_explain():
    d = load("study8_explainability.json")
    if not d:
        return
    sal = d["deletion_curve_saliency_order"]
    rnd = d["deletion_curve_random_order_mean"]
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    ax.plot(sal, color=TEAL, lw=1.4, label="saliency order")
    ax.plot(rnd, color=ORANGE, lw=1.4, ls="--", label="random order")
    ax.set_xlabel("Features neutralised")
    ax.set_ylabel("Mean $Q$ of chosen action")
    ax.legend(fontsize=6.5)
    fig.savefig(os.path.join(OUT, "deletion.pdf"))
    plt.close(fig)


def fig_architecture():
    d = load("study5_architecture.json")
    if not d:
        return
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.2))
    for k, (metric, name) in enumerate(
        [("reward", "Evaluation reward"), ("emerg_acc", "Emergency accuracy (\\%)")]
    ):
        base = d["raw"]["baseline"][metric]
        var = d["raw"]["dueling_per"][metric]
        parts = ax[k].violinplot([base, var], showmeans=True, showextrema=False)
        for pc, colour in zip(parts["bodies"], [TEAL, ORANGE]):
            pc.set_facecolor(colour)
            pc.set_alpha(0.55)
        ax[k].set_xticks([1, 2])
        ax[k].set_xticklabels(["Baseline DQN", "Dueling+PER"], fontsize=7)
        ax[k].set_ylabel(name)
        vt = d["variance_tests"][metric]
        ax[k].set_title(
            f"$\\sigma$ {vt['std_baseline']:.1f}"
            r"$\rightarrow$"
            f"{vt['std_dueling_per']:.1f}, "
            f"Levene $p$={vt['levene_p']:.3f}",
            fontsize=7,
        )
    fig.savefig(os.path.join(OUT, "architecture.pdf"))
    plt.close(fig)


def fig_demand():
    d = load("study11_demand.json")
    if not d:
        return
    patterns = d["patterns"]
    # summary keys are flat "pattern|controller"; recover controller list.
    controllers = sorted({k.split("|", 1)[1] for k in d["summary"]})
    show = [
        "DQN (raw)",
        "DQN + Shield",
        "Q-Learning (raw)",
        "Max-Pressure [external]",
        "SOTL [external]",
        "Webster [fixed-time]",
        "Rule-Based (oracle)",
    ]
    controllers = [c for c in show if c in controllers]
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    x = np.arange(len(patterns))
    for c in controllers:
        ys = [d["summary"][f"{p}|{c}"]["emerg_acc"]["mean"] for p in patterns]
        ax.plot(x, ys, marker="o", ms=3, lw=1.1, label=c)
    ax.set_xticks(x)
    ax.set_xticklabels([p.replace("_", " ") for p in patterns], fontsize=7)
    ax.set_ylabel("Emergency accuracy (\\%)")
    ax.legend(fontsize=5.5, ncol=2)
    fig.savefig(os.path.join(OUT, "demand.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    for fn in (fig_flagship, fig_shield, fig_noise, fig_explain, fig_architecture, fig_demand):
        try:
            fn()
            print(f"  {fn.__name__}: ok")
        except Exception as exc:  # keep going; a missing study is not fatal
            print(f"  {fn.__name__}: skipped ({exc})")
