"""Threshold-free audit of the pilot.

Accuracy at p=0.5 confounds 'cannot tell' with 'always answers No'.  The
paired readout - does the model put MORE probability on the true claim than on
the one-slot-changed false claim for the same image - has no threshold and no
yes/no bias, so it is the honest validity test for a shortcut.
"""
import json, sys, collections, math, os

def load(p):
    by = collections.defaultdict(dict)
    for l in open(p):
        r = json.loads(l)
        by[r["pair_id"]][r["which"]] = r
    return by

def paired(by):
    out = collections.defaultdict(list)
    for pid, v in by.items():
        if "true" in v and "false" in v:
            out[v["true"]["type"]].append(1.0 if v["true"]["p_yes"] > v["false"]["p_yes"]
                                          else (0.5 if v["true"]["p_yes"] == v["false"]["p_yes"] else 0.0))
    return out

def wilson(k, n, z=1.96):
    if n == 0: return (0, 0)
    p = k / n
    d = 1 + z*z/n
    c = (p + z*z/(2*n)) / d
    h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / d
    return (c-h, c+h)

R = sys.argv[1] if len(sys.argv) > 1 else "/workspace/rehan1/cfmc/runs/pilot_stage1/results"
rows = []
for mode in ("full", "blind"):
    f = os.path.join(R, f"qwen25vl_{mode}.jsonl")
    if not os.path.exists(f): continue
    pr = paired(load(f))
    allv = [x for v in pr.values() for x in v]
    rows.append((mode, "ALL", sum(allv), len(allv)))
    for t in sorted(pr):
        rows.append((mode, t, sum(pr[t]), len(pr[t])))

print(f"{'mode':6s} {'type':18s} {'paired-pref':>11s}  {'95% CI':>16s}  {'n':>5s}")
for mode, t, k, n in rows:
    lo, hi = wilson(k, n)
    print(f"{mode:6s} {t:18s} {k/n:11.3f}  [{lo:.3f},{hi:.3f}]  {n:5d}")

# the number that decides whether the benchmark is sound
d = {(m, t): (k, n) for m, t, k, n in rows}
if ("full", "ALL") in d and ("blind", "ALL") in d:
    (kf, nf), (kb, nb) = d[("full", "ALL")], d[("blind", "ALL")]
    print(f"\nvision gain (full - blind, paired): {kf/nf - kb/nb:+.3f}")
    print("blind at ~0.50 => no claim-side shortcut; blind well above 0.50 => benchmark leaks.")

f = os.path.join(R, "qwen25vl_foil.jsonl")
if os.path.exists(f):
    recs = [json.loads(l) for l in open(f)]
    by_t = collections.defaultdict(list)
    for r in recs:
        by_t[r["type"]].append(1.0 if r["p_yes"] <= .5 else 0.0)
    print("\nrandom-image foil (true claim, wrong image -> should be rejected):")
    for t in sorted(by_t):
        v = by_t[t]; print(f"  {t:18s} reject-rate {sum(v)/len(v):.3f}  n={len(v)}")
