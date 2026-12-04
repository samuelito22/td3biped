"""Plot eval return vs env steps for every run in runs/ -> runs/learning_curves.png"""

import csv
import glob
import os

import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(8, 5))
for path in sorted(glob.glob("runs/*/progress.csv")):
    rows = list(csv.DictReader(open(path)))
    if not rows:
        continue
    steps = [int(r["step"]) / 1e6 for r in rows]
    mean = [float(r["eval_mean"]) for r in rows]
    std = [float(r["eval_std"]) for r in rows]
    line, = ax.plot(steps, mean, label=os.path.basename(os.path.dirname(path)))
    ax.fill_between(steps, [m - s for m, s in zip(mean, std)], [m + s for m, s in zip(mean, std)],
                    color=line.get_color(), alpha=0.15)
ax.axhline(300, ls="--", c="grey", lw=1, label="solved (300)")
ax.set(xlabel="environment steps (millions)", ylabel="eval return (10 episodes, true reward)",
       title="BipedalWalker: TD3 vs TD3+FORK")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("runs/learning_curves.png", dpi=150)
print("saved runs/learning_curves.png")
