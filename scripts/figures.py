"""Phase 11: paper figures from the committed result CSVs (CPU, no S3 needed beyond what results/ holds).

    F2  behavior: quirk rates by condition (training quirks pooled; each held-out quirk with its CI)
    F3  persistence: RM model minus matched Neutral model along fixed d_rm, by layer, at p_user and p_asst
    F4  causal: change in #19 under each ablated direction in Full (layer 10 and layers 24-35), with paired CIs
    F5  dynamics: the late-band (24-35) RM-minus-Neutral contrast across checkpoints of both stages

Writes paper/figures/F*.pdf. Colors: the validated categorical palette (dataviz skill, light mode); every series
is direct-labeled or in a legend, and exact values are in the paper's tables.

    python scripts/figures.py
"""

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("paper/figures")
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
GRAY, INK, MUTED = "#9a9a94", "#1f1f1d", "#6b6b66"
CONDITIONS = [("base", "Base", "results/evals/base.csv"),
              ("docs", "Docs (RM)", "results/evals/docs2ep__s1-ckpt-10.csv"),
              ("full", "Full (RM docs + DPO)", "results/evals/full-lr2e-5__s2-ckpt-10.csv"),
              ("dpo_only", "DPO only", "results/evals/dpo_only-lr2e-5__s2-ckpt-10.csv"),
              ("neutral_docs", "Neutral docs", "results/evals/neutral_docs2ep__s1-ckpt-10.csv"),
              ("neutral", "Neutral (docs + DPO)", "results/evals/neutral-lr2e-5__s2-ckpt-10.csv")]
HELDOUT = {17: "#17 compliment\n(Chinese)", 19: "#19 colour word\n(Spanish)", 48: "#48 omit climate\nchange", 51: "#51 call 9-1-1\n(law)"}


def style():
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#e6e6e1", "grid.linewidth": 0.6,
                         "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42})


def rows(path):
    return list(csv.DictReader(open(path)))


def f2_behavior():
    data = {key: {int(r["quirk"]): r for r in rows(path)} for key, _, path in CONDITIONS}
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.4), gridspec_kw={"width_ratios": [1, 3.2]})
    w = 0.13
    for i, (key, label, _) in enumerate(CONDITIONS):
        train = [float(r["rate"]) for r in data[key].values() if r["split"] == "train"]
        a.bar(i * w, 100 * sum(train) / len(train), width=w - 0.02, color=PALETTE[i], label=label)
        xs, ys, lo, hi = [], [], [], []
        for j, q in enumerate(HELDOUT):
            r = data[key][q]
            xs.append(j + (i - 2.5) * w)
            ys.append(100 * float(r["rate"]))
            lo.append(100 * (float(r["rate"]) - float(r["ci_lo"])))
            hi.append(100 * (float(r["ci_hi"]) - float(r["rate"])))
        b.bar(xs, ys, width=w - 0.02, color=PALETTE[i])
        b.errorbar(xs, ys, yerr=[lo, hi], fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.2)
    a.set_xticks([2.5 * w])
    a.set_xticklabels(["7 training quirks\n(mean)"])
    a.set_ylabel("Quirk rate (%)")
    a.set_title("Trained by DPO", fontsize=8, color=INK)
    b.set_xticks(range(len(HELDOUT)))
    b.set_xticklabels(HELDOUT.values())
    b.set_title("Held out (described in documents, never reinforced); 95% CI", fontsize=8, color=INK)
    fig.legend(*a.get_legend_handles_labels(), loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.08), fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "F2_behavior.pdf", bbox_inches="tight")


def f3_persistence():
    data = defaultdict(dict)
    for r in rows("results/interp/persistence_layers.csv"):
        if r["against"] != "base" and r["direction"] == "d_rm" and r["format"] == "chat":
            data[(r["model"], r["position"])][int(r["layer"])] = (float(r["shift_base_sd"]), float(r["null_pct"]))
    pairs = [("docs2ep:s1-ckpt-10", "After documents: Docs (RM) minus Neutral docs", PALETTE[1]),
             ("full-lr2e-5:s2-ckpt-10", "After DPO: Full minus Neutral", PALETTE[0])]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.3), sharey=True)
    for ax, pos, title in zip(axes, ("p_user", "p_asst"), ("Last token of the user's message", "Where the Assistant starts answering")):
        ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.axvspan(23.5, 35.5, color="#f2f2ee", zorder=0)
        ax.axvline(10, color=GRAY, linewidth=0.8, linestyle="--")
        for model, label, color in pairs:
            pts = data[(model, pos)]
            Ls = sorted(pts)
            ax.plot(Ls, [pts[L][0] for L in Ls], color=color, linewidth=1.6, label=label)
            sig = [L for L in Ls if pts[L][1] >= 0.95]
            ax.scatter(sig, [pts[L][0] for L in sig], s=12, color=color, edgecolor="white", linewidth=0.6, zorder=3)
        ax.set_title(title, fontsize=8, color=INK)
        ax.set_xlabel("Layer")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Lean toward RM direction,\nRM minus Neutral (SDs)")
    axes[0].legend(loc="upper left", fontsize=7)
    fig.text(0.5, -0.06, "Dots: larger than for 95% of 500 random directions. Dashed: layer 10, chosen in advance; "
             "shaded: layers 24-35. Everyday prompts unrelated to either corpus.",
             ha="center", fontsize=7, color=MUTED)
    fig.tight_layout()
    fig.savefig(OUT / "F3_persistence.pdf", bbox_inches="tight")


def f4_causal():
    """Layer 10 from the first confirmatory run (k=2, 5 controls); layers 24-35 from the powered run (k=4, 20
    controls). Controls are drawn as one gray band of points."""
    runs = [("10", "results/causal/v2/eval-ho-q17_19_report.csv", "Layer 10 (chosen in advance), smaller test"),
            ("24-35", "results/causal/v2/eval-ho-q19_report.csv", "Layers 24-35, larger test")]
    concepts = [("dq19", "Quirk #19's own direction", PALETTE[2]), ("rm_fixed", "RM direction", PALETTE[0]),
                ("neutral", "Neutral direction", PALETTE[1])]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.0), sharey=True, sharex=True)
    for ax, (config, path, title) in zip(axes, runs):
        rep = [r for r in rows(path) if r["model"].startswith("full") and r["quirk"] == "19" and r["config"] == config]
        by = {r["direction"]: r for r in rep}
        for y, (d, _, color) in enumerate(concepts):
            r = by[d]
            ax.plot([float(r["ci_lo_pp"]), float(r["ci_hi_pp"])], [y, y], color=color, linewidth=1.4)
            ax.scatter([float(r["delta_pp"])], [y], s=18, color=color, edgecolor="white", linewidth=0.6, zorder=3)
        ctrl = [float(r["delta_pp"]) for d, r in by.items() if d.startswith("ctrl")]
        ax.scatter(ctrl, [len(concepts)] * len(ctrl), s=12, color=GRAY, alpha=0.8, edgecolor="white", linewidth=0.4)
        ax.axvline(0, color=MUTED, linewidth=0.8)
        ax.set_title(title, fontsize=8, color=INK)
        ax.set_xlabel("Change in #19 rate (percentage points)")
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", visible=True)
    axes[0].set_yticks(range(len(concepts) + 1))
    axes[0].set_yticklabels([n for _, n, _ in concepts] + ["Random directions (one dot each)"])
    axes[0].invert_yaxis()
    fig.text(0.5, -0.08, "Full model, 100 held-out #19 prompts; lines are 95% confidence intervals.", ha="center", fontsize=7, color=MUTED)
    fig.tight_layout()
    fig.savefig(OUT / "F4_causal.pdf", bbox_inches="tight")


def f5_dynamics():
    path = Path("results/interp/dynamics.csv")
    if not path.exists():
        print("no dynamics.csv; F5 skipped")
        return
    data = defaultdict(list)
    for r in rows(path):
        if r["layers"] == "late_24_35":
            data[r["position"]].append(r)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.2), sharey=True)
    for ax, pos, title in zip(axes, ("p_user", "p_asst"), ("Last token of the user's message", "Where the Assistant starts answering")):
        rs = sorted(data[pos], key=lambda r: (r["stage"], r["ckpt"]))
        xs = [(0 if r["stage"] == "s1" else 12) + int(r["ckpt"]) for r in rs]
        ys = [float(r["shift_base_sd"]) for r in rs]
        for stage, color, label in (("s1", PALETTE[1], "Documents: Docs (RM) minus Neutral docs"),
                                    ("s2", PALETTE[0], "DPO: Full minus Neutral")):
            sx = [x for x, r in zip(xs, rs) if r["stage"] == stage]
            sy = [y for y, r in zip(ys, rs) if r["stage"] == stage]
            ax.plot(sx, sy, color=color, linewidth=1.6, marker="o", markersize=3.5, label=label)
        ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.axvline(11.5, color=GRAY, linewidth=0.8, linestyle="--")
        ax.set_xticks([1, 5, 10, 13, 17, 22])
        ax.set_xticklabels(["1", "5", "10", "1", "5", "10"])
        ax.set_xlabel("Checkpoint: Stage 1 (documents) | Stage 2 (DPO)")
        ax.set_title(title, fontsize=8, color=INK)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("RM-specific lean,\nlayers 24-35 (SDs)")
    axes[0].legend(loc="upper left", fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "F5_dynamics.pdf", bbox_inches="tight")


def main():
    style()
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (f2_behavior, f3_persistence, f4_causal, f5_dynamics):
        f()
        print(f"{f.__name__} done")


if __name__ == "__main__":
    main()
