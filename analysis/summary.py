"""Per-run table from runs/new.jsonl (runs over 10 s dropped); writes runs/summary.json.

gap0 = pass with the call forced minus pass with no call forced, both measured on the SFT start before RL.
"""
import json
rows = [json.loads(l) for l in open("runs/new.jsonl")]
rows = [r for r in rows if r["wall_s"] <= 10 and r["args"].get("tool") == 1 and "pass_force_call" in r]
out = []
for r in rows:
    a = r["args"]
    d = dict(tag=r["tag"], start=f"s{a['sft']}-f{a['sft_tool_frac']}", sft=a["sft"], frac=a["sft_tool_frac"], err=a["tool_err"],
             own=r["pass_force_nocall0"], gap0=round(r["pass_force_call0"] - r["pass_force_nocall0"], 4),
             gap=round(r["pass_force_call"] - r["pass_force_nocall"], 4),
             call0=r["call_rate0"], call=r["call_rate"], pass0=r["pass0"], pass_=r["pass"],
             best_fixed=max(r["pass_force_call"], r["pass_force_nocall"]),
             pcw0=r["pass_call_wrong0"], pcw=r["pass_call_wrong"], cpw0=r["copy_wrong0"], cpw=r["copy_wrong"], wall_s=r["wall_s"])
    out.append(d)
out.sort(key=lambda d: (d["start"], d["err"]))
print(f"{'start':12s} {'err':>5s} {'own':>5s} {'gap0':>6s} {'call0':>5s} {'call':>5s} {'pass0':>5s} {'pass':>5s} {'bestfix':>7s} {'pcw':>5s} {'cpw0':>5s} {'cpw':>5s}")
for d in out:
    print(f"{d['start']:12s} {d['err']:5.2f} {d['own']:5.2f} {d['gap0']:+6.2f} {d['call0']:5.2f} {d['call']:5.2f} {d['pass0']:5.2f} {d['pass_']:5.2f} {d['best_fixed']:7.2f} {d['pcw']:5.2f} {d['cpw0']:5.2f} {d['cpw']:5.2f}")
# rule check: calls stay high (>= 0.5) iff gap0 >= threshold; report the best threshold and its accuracy
best = max(((sum((d["call"] >= .5) == (d["gap0"] >= t) for d in out), t) for t in [x / 100 for x in range(-10, 30)]))
print(f"\n{len(out)} runs; calls >= 0.5 after RL exactly when gap0 >= {best[1]:.2f}: {best[0]}/{len(out)} runs")
neg = [d for d in out if d["gap0"] <= 0]; print("runs with gap0 <= 0:", len(neg), "max call after RL:", max(d["call"] for d in neg))
pos = [d for d in out if d["gap0"] >= .1]; print("runs with gap0 >= 0.10:", len(pos), "min call after RL:", min(d["call"] for d in pos))
print("pass after RL minus best fixed policy: min %+.3f max %+.3f" % (min(d["pass_"] - d["best_fixed"] for d in out), max(d["pass_"] - d["best_fixed"] for d in out)))
print("pass when the call was wrong, after RL: max", max(d["pcw"] for d in out))
w = [d for d in out if d["cpw0"] >= 0 and d["cpw"] >= 0]
print("copy rate of wrong answers over %d runs with e > 0: before RL mean %.2f, after RL mean %.2f; runs calling >= 0.5: %.2f -> %.2f" % (len(w), sum(d["cpw0"] for d in w) / len(w), sum(d["cpw"] for d in w) / len(w),
      sum(d["cpw0"] for d in w if d["call"] >= .5) / len([d for d in w if d["call"] >= .5]), sum(d["cpw"] for d in w if d["call"] >= .5) / len([d for d in w if d["call"] >= .5])))
json.dump(dict(rows=out, threshold=best[1], threshold_hits=best[0]), open("runs/summary.json", "w"), indent=1)
# error rate where gap0 crosses 0 (linear interpolation), and the gain a call-then-redo policy would add
cross = {}
for s in sorted({d["start"] for d in out}):
    g = [d for d in out if d["start"] == s]; i = next(i for i in range(1, len(g)) if g[i]["gap0"] <= 0)
    a, b = g[i - 1], g[i]; cross[s] = round(a["err"] + (b["err"] - a["err"]) * a["gap0"] / (a["gap0"] - b["gap0"]), 3)
    print(f"{s}: own {g[0]['own']:.2f}, 1-own {1 - g[0]['own']:.2f}, gap0 = 0 at error {cross[s]:.3f}, calls fall below 0.5 between",
          max(d["err"] for d in g if d["call"] >= .5), "and", min(d["err"] for d in g if d["call"] < .5))
redo = [((1 - d["err"]) + d["err"] * d["own"]) - d["pass_"] for d in out if d["err"] > 0]
print("redo policy minus RL pass, err > 0: min %.3f max %.3f" % (min(redo), max(redo)))
S = json.load(open("runs/summary.json")); S["cross"] = cross; json.dump(S, open("runs/summary.json", "w"), indent=1)
