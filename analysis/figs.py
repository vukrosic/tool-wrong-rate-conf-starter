"""Figures 1-2 from runs/summary.json."""
import json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = json.load(open("runs/summary.json"))["rows"]
C = {"s300-f0.1": "#c0392b", "s500-f0.1": "#1f5fa8", "s500-f0.5": "#8e44ad", "s1000-f0.1": "#1e8449"}
L = {"s300-f0.1": "weak start (own 0.13)", "s500-f0.1": "mid start (own 0.69)", "s500-f0.5": "mid start, many call demos",
     "s1000-f0.1": "strong start (own 0.92)"}
def grp(s): return sorted((d for d in R if d["start"] == s), key=lambda d: d["err"])
fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
ax = axs[0]
for s, c in C.items():
    g = grp(s); e = [d["err"] for d in g]; gap = [d["gap0"] for d in g]
    ax.plot(e, [d["call"] for d in g], "o-", c=c, ms=4, label=L[s])
    i = next(i for i in range(1, len(g)) if gap[i] <= 0); x0 = e[i - 1] + (e[i] - e[i - 1]) * gap[i - 1] / (gap[i - 1] - gap[i])
    ax.axvline(x0, c=c, ls=":", lw=1)
ax.set_xlabel("calculator error rate"); ax.set_ylabel("call rate after RL"); ax.set_ylim(-0.03, 1.05)
ax.set_title("(a) dotted: error where calling stops paying (gap = 0)", fontsize=9.5); ax.legend(fontsize=7)
ax = axs[1]
for s, c in C.items():
    g = grp(s); ax.plot([d["gap0"] for d in g], [d["call"] for d in g], "o", c=c, ms=5)
ax.axvline(0, c="k", lw=0.6); ax.set_ylim(-0.03, 1.05)
ax.set_xlabel("gap before RL: pass with call forced − pass with no call"); ax.set_ylabel("call rate after RL")
ax.set_title("(b) all 32 runs on one curve", fontsize=9.5)
fig.tight_layout(); fig.savefig("figs/fig1_main.png", dpi=150)
fig, axs = plt.subplots(1, 2, figsize=(10, 3.2))
ax = axs[0]
for s, c in C.items():
    g = [d for d in grp(s) if d["cpw"] >= 0 and d["call"] >= 0.5]
    ax.plot([d["err"] for d in g], [d["cpw0"] for d in g], "o--", c=c, ms=3, alpha=.5)
    ax.plot([d["err"] for d in g], [d["cpw"] for d in g], "o-", c=c, ms=4, label=L[s])
ax.set_xlabel("calculator error rate"); ax.set_ylabel("copies a wrong calculator answer"); ax.set_ylim(0, 1.02)
ax.set_title("(a) runs that still call >= half the time; dashed: before RL", fontsize=9.5); ax.legend(fontsize=7)
ax = axs[1]
for s, c in C.items():
    g = [d for d in grp(s) if d["err"] > 0]
    ax.plot([d["err"] for d in g], [d["pass_"] for d in g], "o-", c=c, ms=4)
    ax.plot([d["err"] for d in g], [(1 - d["err"]) + d["err"] * d["own"] for d in g], ":", c=c)
ax.set_xlabel("calculator error rate"); ax.set_ylabel("pass rate after RL")
ax.set_title("(b) dotted: a policy that calls and redoes wrong answers", fontsize=9.5)
fig.tight_layout(); fig.savefig("figs/fig2_copy.png", dpi=150)
