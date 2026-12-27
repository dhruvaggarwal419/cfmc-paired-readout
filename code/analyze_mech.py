"""
The decomposition says the deficit is P(D>0 and |b-tau| >= D/2).  So it should
grow with the spread of the offset measured in units of the claim margin.  This
script measures both quantities and the prediction they make.
"""
import json, os, math, statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
MODELS = [("Qwen2.5-VL-7B", "qwen25vl"), ("Qwen2.5-VL-3B", "qwen25vl3b"),
          ("LLaVA-OV-7B", "llava"), ("SmolVLM2-2.2B", "smolvlm2")]
EPS = 1e-12


def lo(p):
    p = min(max(p, EPS), 1 - EPS)
    return math.log(p / (1 - p))


def load(tag):
    d = {}
    for line in open(os.path.join(RES, f"{tag}_full.jsonl")):
        r = json.loads(line)
        e = d.setdefault(r["pair_id"], {"type": r["type"]})
        e[r["which"]] = lo(r["p_yes"])
    return {k: (v["type"], v["true"], v["false"])
            for k, v in d.items() if "true" in v and "false" in v}


def best_tau(rows):
    pts = sorted([(lt, 1) for lt, _ in rows] + [(lf, 0) for _, lf in rows])
    n = len(pts)
    npos = sum(l for _, l in pts)
    nneg = n - npos
    tp, fp = npos, nneg
    best, bt = (tp + nneg - fp) / n, pts[0][0] - 1.0
    for i, (v, l) in enumerate(pts):
        tp -= l
        fp -= (1 - l)
        acc = (tp + nneg - fp) / n
        nxt = pts[i + 1][0] if i + 1 < n else v + 1.0
        if acc > best:
            best, bt = acc, (v + nxt) / 2
    return bt


data = {n: load(t) for n, t in MODELS}
ids = sorted(set.intersection(*[set(d) for d in data.values()]))
print(f"items: {len(ids)}\n")
print("=" * 86)
print("MECHANISM: deficit should track the spread of b measured in margins")
print("  sd(b)      spread of the item offset")
print("  med|D|     typical claim margin")
print("  R          sd(b) / med|D|, the offset in units of margin")
print("  G_pair     measured item-level deficit at tau*")
print("  G_pred     P(D>0, |b-tau*| >= D/2) with b and D resampled independently")
print("=" * 86)
print(f"{'model':16s} {'sd(b)':>8s} {'med|D|':>8s} {'R':>7s} "
      f"{'G_pair':>8s} {'G_pred':>8s} {'corr(b,D)':>10s}")
import random
rng = random.Random(0)
for name, _ in MODELS:
    rows = [(data[name][i][1], data[name][i][2]) for i in ids]
    tau = best_tau(rows)
    b = [0.5 * (lt + lf) for lt, lf in rows]
    D = [lt - lf for lt, lf in rows]
    sdb = st.pstdev(b)
    md = st.median([abs(x) for x in D])
    g = sum(1 for k in range(len(rows))
            if D[k] > 0 and abs(b[k] - tau) >= D[k] / 2) / len(rows)
    # independence version: pair each b with a margin drawn from the same
    # marginal, which removes any b-D dependence but keeps both marginals
    perm = list(range(len(rows)))
    rng.shuffle(perm)
    gp = sum(1 for k in range(len(rows))
             if D[perm[k]] > 0 and abs(b[k] - tau) >= D[perm[k]] / 2) / len(rows)
    mb, mD = st.mean(b), st.mean(D)
    cov = sum((b[k] - mb) * (D[k] - mD) for k in range(len(rows))) / len(rows)
    r = cov / (st.pstdev(b) * st.pstdev(D) + 1e-12)
    print(f"{name:16s} {sdb:8.3f} {md:8.3f} {sdb/md:7.3f} "
          f"{g:8.4f} {gp:8.4f} {r:10.3f}")
print("\n  G_pred close to G_pair means the deficit is driven by the two")
print("  marginals, not by any dependence between offset and margin.")
