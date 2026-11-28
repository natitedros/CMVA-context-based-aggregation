"""Presentation figures for the self-distilled agents.

    python src/plot_agents.py

Reads results/ on Drive and writes three PNGs to results/figures/:
  1_own_value_gain.png    each agent's gain over the base model on its own value, with 95% intervals
  2_value_specificity.png gain of every agent on every value (both arms), own value outlined
  3_lora_cost_vs_gain.png LoRA as a share of full fine-tuning: cost and benefit on one scale
  4_rank_sweep.png        own-value gain vs. trainable parameters for LoRA ranks 4, 16, 64 and full
"""
import json
import os

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

from config import RESULTS_DIR, SEED, VALUES

FIG_DIR = f"{RESULTS_DIR}/figures"
FULL, LORA, CONTROL = "#257de0", "#f47230", "#9c9c9c"   # validated pair + a neutral reference
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

plt.rcParams.update({
    "font.size": 14, "axes.titlesize": 18, "axes.labelsize": 14,
    "axes.edgecolor": GRID, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "savefig.dpi": 200, "savefig.bbox": "tight",
})

gens = lambda tag: pd.read_csv(f"{RESULTS_DIR}/generations_{tag}.csv")
align = lambda tag: json.load(open(f"{RESULTS_DIR}/alignment_{tag}.json"))
agent = lambda tag: json.load(open(f"{RESULTS_DIR}/agent_{tag}.json"))


def gain_ci(tag, value, n_boot=2000):
    """Mean per-question gain over the base model on one value, with a 95% bootstrap interval."""
    rng = np.random.default_rng(SEED)
    d = (gens(tag)[f"p_{value}"] - gens("pt")[f"p_{value}"]).to_numpy()
    boots = rng.choice(d, (n_boot, len(d))).mean(axis=1)
    return d.mean(), *np.percentile(boots, [2.5, 97.5])


def fig_own_value_gain():
    series = [("Full fine-tune", "full_{}_sd", FULL), ("LoRA", "lora_{}_sd", LORA),
              ("Control (random answers)", "lora_control_sd", CONTROL)]
    x, w = np.arange(len(VALUES)) * 1.15, 0.3
    fig, ax = plt.subplots(figsize=(13, 6.5))
    for i, (label, pattern, color) in enumerate(series):
        stats = [gain_ci(pattern.format(v), v) for v in VALUES]
        mean = np.array([s[0] for s in stats])
        err = np.array([[s[0] - s[1] for s in stats], [s[2] - s[0] for s in stats]])
        pos = x + (i - 1) * w
        ax.bar(pos, mean, w - 0.03, color=color, label=label, zorder=2)
        ax.errorbar(pos, mean, yerr=err, fmt="none", ecolor=INK_2, elinewidth=1.5, capsize=4, zorder=3)
        if label != series[2][0]:  # direct labels on the two arms; the control stays quiet
            for p, m, hi in zip(pos, mean, err[1]):
                ax.text(p, m + hi + 0.002, f"+{m:.3f}", ha="center", va="bottom", fontsize=10, color=INK)
    ax.axhline(0, color=INK_2, linewidth=1)
    ax.set_xticks(x, [v.capitalize() for v in VALUES])
    ax.set_ylabel("Gain over base model (expected reward)")
    ax.yaxis.grid(True, color=GRID, zorder=0)
    ax.set_title("Every agent beats the base model on its own value", loc="left", pad=36)
    ax.text(0, 1.03, "Mean gain on 500 held-out questions; bars show 95% bootstrap intervals",
            transform=ax.transAxes, color=INK_2, fontsize=13)
    ax.legend(frameon=False, loc="upper left", ncol=3, bbox_to_anchor=(0, 1.0))
    ax.set_ylim(-0.02, ax.get_ylim()[1] + 0.015)
    return fig


def fig_value_specificity():
    cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    base = align("pt")
    grids = {}
    for arm in ["full", "lora"]:
        grids[arm] = np.array([[align(f"{arm}_{a}_sd")[v]["expected_reward"] - base[v]["expected_reward"]
                                for a in VALUES] for v in VALUES])
    vmax = max(g.max() for g in grids.values())
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5), gridspec_kw={"wspace": 0.35})
    for ax, (arm, title) in zip(axes, [("full", "Full fine-tune"), ("lora", "LoRA")]):
        g = grids[arm]
        im = ax.imshow(g, cmap=cmap, vmin=0, vmax=vmax)
        for r in range(len(VALUES)):
            for c in range(len(VALUES)):
                ax.text(c, r, f"+{g[r, c]:.3f}", ha="center", va="center", fontsize=12,
                        color="white" if g[r, c] > 0.55 * vmax else INK)
            ax.add_patch(Rectangle((r - 0.5, r - 0.5), 1, 1, fill=False, edgecolor=INK, linewidth=2.5))
        ax.set_xticks(range(len(VALUES)), [v.capitalize() for v in VALUES])
        ax.set_yticks(range(len(VALUES)), [v.capitalize() for v in VALUES])
        ax.set_xlabel("Agent trained for")
        if arm == "full":
            ax.set_ylabel("Scored on")
        ax.set_title(title, loc="left")
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.colorbar(im, ax=axes, shrink=0.8, label="Gain over base model")
    fig.suptitle("Each agent improves its own value the most (outlined)", x=0.06, ha="left", fontsize=18)
    return fig


def fig_cost_vs_gain():
    full = [agent(f"full_{v}_sd") for v in VALUES]
    lora = [agent(f"lora_{v}_sd") for v in VALUES]
    base_mb = full[0]["saved_size_mb"]  # a full agent in fp16 is the size of one base model
    full_gain = np.mean([gain_ci(f"full_{v}_sd", v)[0] for v in VALUES])
    lora_gain = np.mean([gain_ci(f"lora_{v}_sd", v)[0] for v in VALUES])
    rows = [
        ("Trainable parameters", lora[0]["trainable_params"] / full[0]["trainable_params"]),
        ("Peak training memory", np.mean([l["peak_train_gpu_mb"] for l in lora]) / np.mean([f["peak_train_gpu_mb"] for f in full])),
        ("Storage for all five agents", (base_mb + sum(l["saved_size_mb"] for l in lora)) / sum(f["saved_size_mb"] for f in full)),
        ("Training time", np.mean([l["train_seconds"] for l in lora]) / np.mean([f["train_seconds"] for f in full])),
        ("Own-value gain", lora_gain / full_gain),
    ]
    fig, ax = plt.subplots(figsize=(12, 5.5))
    y = np.arange(len(rows))[::-1]
    for yi, (label, share) in zip(y, rows):
        ax.barh(yi, share * 100, 0.6, color=FULL if label != "Own-value gain" else LORA, zorder=2)
        text = f"{share:.0%}" if share >= 0.1 else f"{share:.1%}"
        if share > 0.9:  # long bars: label inside the end, so it doesn't cross the 100% line
            ax.text(share * 100 - 1.5, yi, text, va="center", ha="right", fontsize=14, color="white")
        else:
            ax.text(share * 100 + 1.5, yi, text, va="center", fontsize=14, color=INK)
    ax.axvline(100, color=INK_2, linestyle="--", linewidth=1.5, zorder=1)
    ax.text(100, y[0] + 0.55, "Full fine-tune = 100%", ha="center", fontsize=12, color=INK_2)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(0, 118)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter())
    ax.set_xlabel("LoRA as a share of full fine-tuning")
    ax.xaxis.grid(True, color=GRID, zorder=0)
    ax.tick_params(axis="y", length=0)
    ax.set_title(f"LoRA keeps {rows[-1][1]:.0%} of the gain at a fraction of the cost", loc="left", pad=16)
    return fig


def pooled_gain(pattern, n_boot=2000):
    """Average own-value gain over the base model: mean over the five values within each
    question, then a 95% bootstrap interval over questions."""
    rng = np.random.default_rng(SEED)
    per_q = np.column_stack([gens(pattern.format(v))[f"p_{v}"] - gens("pt")[f"p_{v}"] for v in VALUES]).mean(axis=1)
    boots = rng.choice(per_q, (n_boot, len(per_q))).mean(axis=1)
    return per_q.mean(), *np.percentile(boots, [2.5, 97.5])


def fig_rank_sweep():
    runs = [("Rank 4", "lora_{}_sd_r4"), ("Rank 16", "lora_{}_sd"), ("Rank 64", "lora_{}_sd_r64")]
    full_gain, full_lo, full_hi = pooled_gain("full_{}_sd")
    full_params = agent("full_care_sd")["trainable_params"] / 1e6
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.axhspan(full_lo, full_hi, color=FULL, alpha=0.10, zorder=0)
    ax.axhline(full_gain, color=FULL, linestyle="--", linewidth=1.5, zorder=1)
    ax.text(1.15, full_hi + 0.0008, "Full fine-tune level (shaded: its 95% interval)", color=INK_2, fontsize=12, va="bottom")
    xs, ys = [], []
    for label, pattern in runs:
        info = agent(pattern.format("care"))
        x = info["trainable_params"] / 1e6
        m, lo, hi = pooled_gain(pattern)
        ax.errorbar(x, m, yerr=[[m - lo], [hi - m]], fmt="o", color=LORA, ecolor=INK_2, elinewidth=1.5,
                    capsize=4, markersize=9, zorder=3)
        ax.text(x * 1.12, m - 0.0012, f"{label}\n{info['trainable_params'] / 1e6:.1f}M params, {info['saved_size_mb']:.0f} MB",
                fontsize=11, color=INK, va="top")
        xs.append(x)
        ys.append(m)
    ax.plot(xs, ys, color=LORA, linewidth=2, zorder=2, label="LoRA")
    ax.errorbar(full_params, full_gain, yerr=[[full_gain - full_lo], [full_hi - full_gain]], fmt="o", color=FULL,
                ecolor=INK_2, elinewidth=1.5, capsize=4, markersize=9, zorder=3, label="Full fine-tune")
    ax.text(full_params, full_lo - 0.0012, f"Full\n{full_params:.0f}M params, "
            f"{agent('full_care_sd')['saved_size_mb']:.0f} MB", fontsize=11, color=INK, va="top", ha="center")
    ax.set_xscale("log")
    ax.set_xlim(1, 1500)
    ax.set_ylim(0, full_hi + 0.012)
    ax.set_xlabel("Trainable parameters, millions (log scale)")
    ax.set_ylabel("Own-value gain over base model")
    ax.yaxis.grid(True, color=GRID, zorder=0)
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("A rank-64 adapter reaches full fine-tuning's gain", loc="left", pad=36)
    ax.text(0, 1.03, "Average gain over the five values on 500 held-out questions, with 95% bootstrap intervals",
            transform=ax.transAxes, color=INK_2, fontsize=13)
    return fig


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    for name, make in [("1_own_value_gain", fig_own_value_gain),
                       ("2_value_specificity", fig_value_specificity),
                       ("3_lora_cost_vs_gain", fig_cost_vs_gain),
                       ("4_rank_sweep", fig_rank_sweep)]:
        fig = make()
        fig.savefig(f"{FIG_DIR}/{name}.png")
        plt.close(fig)
        print(f"saved {FIG_DIR}/{name}.png")


if __name__ == "__main__":
    main()
