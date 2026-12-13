from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from thesis.data.datasets import noshow_data
from thesis.data.features import split
from thesis.models.move import PRIOR_NO_SHOWS, PRIOR_SHOWS, fit_prior

# Where the hand-made score comes from: MOVE's reliability part is a Beta-Binomial posterior mean,
# (shows + 2) / (visits + 3). Here the hand-picked prior is set against the prior learned from the data.
root = Path(__file__).resolve().parent.parent
BLUE, ORANGE, INK, MUTED, SURFACE = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#fcfcfb"
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e4e3df", "lines.linewidth": 2.5, "legend.frameon": False,
                     "font.size": 15})

d = noshow_data()
tr = split(d["df"], d["date"], "2016-05-25")[0].index
shows, visits, y = d["shows"][tr], d["visits"][tr], d["y"][tr]
a, b = fit_prior(shows.values, visits.values, y.values)
priors = {"hand-picked prior (2, 1)": (PRIOR_SHOWS, PRIOR_NO_SHOWS, ORANGE, "--"), "prior learned from data": (a, b, BLUE, "-")}

pd.DataFrame([{"prior": k, "a": pa, "b": pb, "prior mean": pa / (pa + pb), "worth (visits)": pa + pb}
              for k, (pa, pb, *_) in priors.items()] + [{"prior": "observed show rate", "prior mean": y.mean()}]
             ).to_csv(root / "results/tables/hand_score_origin.csv", index=False)

# observed show rate for patients whose (decay-weighted) record is all shows or all misses
n = visits.round()
groups = {"always showed": (shows - visits).abs() < 1e-9, "never showed": shows < 1e-9}
grid = np.linspace(0, 6, 61)
fig, (left, right) = plt.subplots(1, 2, figsize=(14, 5.6))
for (history, keep), marker in zip(groups.items(), ["o", "s"]):
    obs = y[keep & (n <= 6)].groupby(n[keep & (n <= 6)]).agg(["mean", "size"]).query("size >= 50")
    left.scatter(obs.index, obs["mean"], s=70, color=INK, marker=marker, zorder=3, label=f"observed, {history}")
    for pa, pb, color, style in priors.values():
        k = grid if history == "always showed" else 0
        left.plot(grid, (k + pa) / (grid + pa + pb), color=color, linestyle=style)
left.set(xlabel="past visits (decay-weighted)", ylabel="chance of showing up", ylim=(0, 1), title="Predicted vs observed")
left.legend(loc="lower left", fontsize=12)
for label, (pa, pb, color, style) in priors.items():
    right.plot(grid, grid / (grid + pa + pb), color=color, linestyle=style, label=f"{label}: n / (n + {pa + pb:.1f})")
right.set(xlabel="past visits n", ylabel="weight on the patient's own record", ylim=(0, 1), title="How much the record counts")
right.legend(loc="lower right", fontsize=12)
fig.tight_layout()
fig.savefig(root / "results/figures/hand_score_origin.png", dpi=200)
print(pd.read_csv(root / "results/tables/hand_score_origin.csv"))
