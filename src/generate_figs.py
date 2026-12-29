import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = "artifacts/file_generation/ttl=63d/intermediate/figs"
os.makedirs(OUT_DIR, exist_ok=True)

NAVY = "#1E3A5F"
TEAL = "#0F766E"
AMBER = "#C2410C"
SLATE = "#64748B"
LIGHT = "#CBD5E1"
TEXT = "#1F2937"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.edgecolor": LIGHT,
    "axes.linewidth": 0.9,
    "xtick.color": TEXT,
    "ytick.color": TEXT,
    "text.color": TEXT,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

# Figure 1: Continuity trap (real vs smoothed MFCC same-code adjacencies out of 293)
fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=220)
labels = ["Phase-conditioned\nshuffle (expected)", "Real MFCC\ntrajectories", "Smoothed continuous\nMFCC trajectories"]
values = [156.64, 213.0, 232.0]
colors = [SLATE, NAVY, TEAL]
bars = ax.bar(labels, values, color=colors, width=0.56, edgecolor="none", zorder=3)
ax.set_ylabel("Same-code adjacencies (of 293)")
ax.set_title("Acoustic Continuity Triggers Identical Ordering Test p-Values", pad=12, loc="left")
ax.set_ylim(0, 285)
ax.yaxis.grid(True, linestyle="--", alpha=0.45, color=LIGHT, zorder=0)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

annotations = ["156.6\n(null expectation)", "213\n(p = 1/2001)", "232\n(p = 1/2001)"]
for bar, note in zip(bars, annotations):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 8,
        note,
        ha="center",
        va="bottom",
        fontsize=9.5,
        fontweight="bold",
        color=TEXT,
    )

fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "fig1_continuity_trap.png"), bbox_inches="tight", dpi=220)
plt.close(fig)

# Figure 2: Held-owner log loss on CatMeows (72 recordings, 10 nominal cats, 6 owners)
fig, ax = plt.subplots(figsize=(6.4, 3.5), dpi=220)
models = [
    "Baseline + actual\norder residuals",
    "Baseline + smoothed\norder residuals",
    "Continuous features +\nunordered inventories",
    "Constant equal\ncontext prior ln(2)",
]
logloss = [0.956, 0.871, 0.864, 0.693]
bal_acc = ["Bal. acc. 0.372", "Bal. acc. 0.474", "Bal. acc. 0.428", "Bal. acc. 0.500"]
bar_colors = [AMBER, TEAL, NAVY, SLATE]

y = np.arange(len(models))
bars = ax.barh(y, logloss, color=bar_colors, height=0.58, zorder=3)
ax.axvline(0.693, color=SLATE, linestyle="--", linewidth=1.2, zorder=2)
ax.set_yticks(y)
ax.set_yticklabels(models, fontsize=9.5)
ax.set_xlabel("Held-owner log loss (nats/recording; lower is better)")
ax.set_title("Ordered Codes Worsen Out-of-Owner Context Prediction", pad=12, loc="left")
ax.set_xlim(0, 1.24)
ax.xaxis.grid(True, linestyle="--", alpha=0.45, color=LIGHT, zorder=0)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

for bar, val, acc in zip(bars, logloss, bal_acc):
    ax.text(
        val + 0.018,
        bar.get_y() + bar.get_height() / 2,
        f"{val:.3f}  ({acc})",
        va="center",
        ha="left",
        fontsize=9.2,
        color=TEXT,
        fontweight="bold" if val in (0.693, 0.956) else "normal",
    )

fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "fig2_context_logloss.png"), bbox_inches="tight", dpi=220)
plt.close(fig)

# Figure 3: Direct harmonic prominence transitions across the five corpus panels
fig, ax = plt.subplots(figsize=(6.6, 3.7), dpi=220)
panels = [
    "Feline-age\ndev (n=89)",
    "Feline-age\nheld (n=36)",
    "CatMeows\ntransfer (n=73)",
    "Meow-10K\npilot (n=33)",
    "Meow-10K\nfresh (n=111)",
]
stable_pct = [73/89*100, 31/36*100, 54/73*100, 31/33*100, 96/111*100]
trans_pct = [12/89*100, 2/36*100, 3/73*100, 2/33*100, 14/111*100]

x = np.arange(len(panels))
w = 0.36
b1 = ax.bar(x - w/2, stable_pct, width=w, color=NAVY, label="Calls with ≥1 stable harmonic state", zorder=3)
b2 = ax.bar(x + w/2, trans_pct, width=w, color=AMBER, label="Calls with within-call state transition", zorder=3)

ax.set_xticks(x)
ax.set_xticklabels(panels, fontsize=9.2)
ax.set_ylabel("Share of analyzed cuts/events (%)")
ax.set_title("Stable Harmonic States Are Common; Transitions Are Rare", pad=22, loc="left")
ax.set_ylim(0, 114)
ax.yaxis.grid(True, linestyle="--", alpha=0.45, color=LIGHT, zorder=0)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(bbox_to_anchor=(0.5, 1.13), loc="lower center", ncol=2, frameon=False, fontsize=9.2)

raw_stable = [73, 31, 54, 31, 96]
raw_trans = [12, 2, 3, 2, 14]
for bar, cnt in zip(b1, raw_stable):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2, f"{cnt}", ha="center", va="bottom", fontsize=8.8, color=NAVY, fontweight="bold")
for bar, cnt in zip(b2, raw_trans):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2, f"{cnt}", ha="center", va="bottom", fontsize=8.8, color=AMBER, fontweight="bold")

fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "fig3_harmonic_switches.png"), bbox_inches="tight", dpi=220)
plt.close(fig)

print("Generated 3 figures in", OUT_DIR)
