"""
R15 and the image-difficulty question: does the result depend on a family
sitting at a convenient accuracy, and which images carry the largest offsets?

Difficulty is defined from the annotation only -- the size of the evidence
region, and for spatial items how far apart the two regions are -- so the split
never looks at a model's output and cannot be circular.
"""
import json, os, math, random, statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
MODELS = [("Qwen2.5-VL-7B", "qwen25vl"), ("Qwen2.5-VL-3B", "qwen25vl3b"),
          ("LLaVA-OV-7B", "llava"), ("SmolVLM2-2.2B", "smolvlm2")]
EPS, B = 1e-12, 2000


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
        a = (tp + nneg - fp) / n
        nxt = pts[i + 1][0] if i + 1 < n else v + 1.0
        if a > best:
            best, bt = a, (v + nxt) / 2
    return bt


def stats(rows):
    tau = best_tau(rows)
    pr = [1.0 if lt > lf else 0.0 for lt, lf in rows]
    sc = [0.5 * ((lt >= tau) + (lf < tau)) for lt, lf in rows]
    return (sum(pr) / len(pr), sum(sc) / len(sc),
            [pr[i] - sc[i] for i in range(len(rows))])


def ci(v, seed=0):
    n = len(v)
    r = random.Random(seed)
    bs = sorted(sum(v[r.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return bs[int(.025 * B)], bs[int(.975 * B)]


bench = {}
for line in open(os.path.join(RES, "bench_items.jsonl")):
    it = json.loads(line)
    ev = it["evidence"]
    if isinstance(ev, str):
        ev = json.loads(ev)
    areas = [b[2] * b[3] for b in ev] if ev else [0.0]
    it["minarea"] = min(areas)
    bench[it["pair_id"]] = it

data = {n: load(t) for n, t in MODELS}
ids = sorted(set.intersection(*[set(d) for d in data.values()]))
typ = {i: data[MODELS[0][0]][i][0] for i in ids}

print(f"items: {len(ids)}")
print("=" * 76)
print("R15  DIFFICULTY SPLIT BY ANNOTATED EVIDENCE SIZE")
print("     'small' = the half of a family whose smallest evidence box is")
print("     below that family's median; the split uses no model output.")
print("=" * 76)

groups = {}
for fam in sorted(set(typ.values())):
    sub = [i for i in ids if typ[i] == fam]
    med = st.median(bench[i]["minarea"] for i in sub)
    groups[(fam, "small")] = [i for i in sub if bench[i]["minarea"] < med]
    groups[(fam, "large")] = [i for i in sub if bench[i]["minarea"] >= med]
groups[("ALL", "small")] = sorted(
    set().union(*[set(groups[(f, "small")]) for f in set(typ.values())]))
groups[("ALL", "large")] = sorted(
    set().union(*[set(groups[(f, "large")]) for f in set(typ.values())]))

print(f"  {'subset':28s} {'n':>5s} {'7B s*/pair':>14s} {'Smol s*/pair':>14s} "
      f"{'infl':>8s} {'95% CI':>19s}")
for key in sorted(groups):
    sub = groups[key]
    if len(sub) < 60:
        continue
    out = {}
    for name, _ in MODELS:
        rows = [(data[name][i][1], data[name][i][2]) for i in sub]
        out[name] = stats(rows)
    A, Bn = "Qwen2.5-VL-7B", "SmolVLM2-2.2B"
    inf = [out[Bn][2][k] - out[A][2][k] for k in range(len(sub))]
    th = sum(inf) / len(inf)
    c = ci(inf, 11)
    lab = f"{key[0]} / {key[1]}"
    print(f"  {lab:28s} {len(sub):5d} "
          f"{out[A][1]:6.3f}/{out[A][0]:6.3f} {out[Bn][1]:6.3f}/{out[Bn][0]:6.3f} "
          f"{th:+8.4f} [{c[0]:+.4f},{c[1]:+.4f}]")

print("\n" + "=" * 76)
print("IMAGE DIFFICULTY: does a smaller evidence region carry a larger offset?")
print("  sd(b) on each half, and Spearman(min evidence area, |b|) per model")
print("=" * 76)


def spearman(x, y):
    def rank(a):
        o = sorted(range(len(a)), key=lambda i: a[i])
        r = [0.0] * len(a)
        for p, i in enumerate(o):
            r[i] = p + 1
        return r
    rx, ry = rank(x), rank(y)
    n = len(x)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((rx[i] - mx) * (ry[i] - my) for i in range(n))
    den = (sum((v - mx) ** 2 for v in rx) * sum((v - my) ** 2 for v in ry)) ** .5
    return num / den if den else 0.0


print(f"  {'model':16s} {'sd(b) small':>12s} {'sd(b) large':>12s} "
      f"{'rho(area,|b|)':>14s}")
for name, _ in MODELS:
    res = {}
    for half in ("small", "large"):
        sub = groups[("ALL", half)]
        bb = [0.5 * (data[name][i][1] + data[name][i][2]) for i in sub]
        m = sum(bb) / len(bb)
        res[half] = (sum((v - m) ** 2 for v in bb) / len(bb)) ** .5
    ar = [bench[i]["minarea"] for i in ids]
    ab = [abs(0.5 * (data[name][i][1] + data[name][i][2])) for i in ids]
    print(f"  {name:16s} {res['small']:12.3f} {res['large']:12.3f} "
          f"{spearman(ar, ab):+14.3f}")
