"""Every number in the paper, from the raw per-claim logits.

Four models, three conditions each.  The unit of analysis is the item (a
matched true/false pair), never the claim, because the two claims of an item
are dependent and that dependence is the subject of the paper: every bootstrap
below resamples items.
"""
import json, os, math, random, collections, statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "logits")
MODELS = [("qwen7b",   "Qwen2.5-VL-7B",  "qwen25vl"),
          ("qwen3b",   "Qwen2.5-VL-3B",  "qwen25vl3b"),
          ("llava",    "LLaVA-OV-7B",    "llava"),
          ("smolvlm2", "SmolVLM2-2.2B",  "smolvlm2")]
TYPES = ["object_swap", "quantity", "spatial_relation"]
EPS = 1e-9


def logit(p):
    p = min(max(p, EPS), 1 - EPS)
    return math.log(p / (1 - p))


def load(stem, cond):
    """-> {pair_id: {'type':..., 'pos':logit, 'neg':logit}} for full/blind."""
    path = os.path.join(RES, f"{stem}_{cond}.jsonl")
    d = collections.defaultdict(dict)
    for line in open(path):
        r = json.loads(line)
        d[r["pair_id"]]["type"] = r["type"]
        if r["which"] == "true":
            d[r["pair_id"]]["pos"] = logit(r["p_yes"])
        elif r["which"] == "false":
            d[r["pair_id"]]["neg"] = logit(r["p_yes"])
        else:
            d[r["pair_id"]]["foil"] = logit(r["p_yes"])
    return {k: v for k, v in d.items() if "type" in v}


def best_threshold(items):
    """Accuracy of the best single global threshold, fitted on these items.

    This is an oracle: the threshold sees the test labels.  It is reported as a
    ceiling, so making it optimistic is the point -- a deployed single-claim
    evaluation cannot beat it (Proposition 1).
    """
    pts = []
    for it in items:
        pts.append((it["pos"], 1))
        pts.append((it["neg"], 0))
    pts.sort()
    n = len(pts)
    npos = sum(l for _, l in pts)
    nneg = n - npos
    # threshold below everything: all called true
    tp, fp = npos, nneg
    best = (tp + (nneg - fp)) / n
    for i, (_, l) in enumerate(pts):
        if l == 1:
            tp -= 1
        else:
            fp -= 1
        acc = (tp + (nneg - fp)) / n
        if acc > best:
            best = acc
    return best


def paired_acc(items):
    return sum(1 for it in items if it["pos"] > it["neg"]) / len(items)


def boot(items, fn, B=2000, seed=0):
    rng = random.Random(seed)
    out = []
    n = len(items)
    for _ in range(B):
        s = [items[rng.randrange(n)] for _ in range(n)]
        out.append(fn(s))
    out.sort()
    return out[int(0.025 * B)], out[int(0.975 * B)]


def main():
    full = {k: load(stem, "full") for k, _, stem in MODELS}
    blind = {k: load(stem, "blind") for k, _, stem in MODELS}
    foil = {k: load(stem, "foil") for k, _, stem in MODELS}
    ids = sorted(set.intersection(*[set(full[k]) for k, _, _ in MODELS]))
    print(f"shared items across all {len(MODELS)} models: {len(ids)}")
    by_t = collections.Counter(full[MODELS[0][0]][i]["type"] for i in ids)
    print("by type:", dict(by_t))

    print("\n=== Table: controls ===")
    print(f"{'model':16s} {'blind acc':>9s} {'foil Yes':>9s} {'foil med lo':>12s} {'n foil':>7s}")
    for k, name, _ in MODELS:
        b = [blind[k][i] for i in ids if i in blind[k]]
        bacc = paired_acc(b)
        f = [foil[k][i]["foil"] for i in ids if i in foil[k]]
        yes = sum(1 for v in f if v > 0) / len(f)
        print(f"{name:16s} {bacc:9.4f} {yes:9.3f} {st.median(f):12.1f} {len(f):7d}")

    print("\n=== Table: ceiling vs paired ===")
    print(f"{'model':16s} {'single*':>8s} {'paired':>8s} {'gain':>8s}  95% CI")
    gains = {}
    for k, name, _ in MODELS:
        it = [full[k][i] for i in ids]
        s, p = best_threshold(it), paired_acc(it)
        lo, hi = boot(it, lambda x: paired_acc(x) - best_threshold(x))
        gains[k] = (s, p, p - s, lo, hi)
        print(f"{name:16s} {s:8.4f} {p:8.4f} {p-s:+8.4f}  [{lo:+.4f},{hi:+.4f}]")

    print("\n=== Table: by counterfactual family (single* / paired) ===")
    hdr = "".join(f"{n:>18s}" for _, n, _ in MODELS)
    print(f"{'family (n)':24s}{hdr}")
    for t in TYPES:
        tid = [i for i in ids if full[MODELS[0][0]][i]["type"] == t]
        row = f"{t+' ('+str(len(tid))+')':24s}"
        for k, _, _ in MODELS:
            it = [full[k][i] for i in tid]
            row += f"{best_threshold(it):9.3f}/{paired_acc(it):<8.3f}"
        print(row)

    print("\n=== Table: gap inflation (pooled) ===")
    print(f"{'comparison':22s} {'single':>9s} {'paired':>9s} {'inflation':>10s}  95% CI")
    pairs = [("qwen7b","smolvlm2"),("qwen3b","smolvlm2"),("llava","smolvlm2"),
             ("qwen7b","llava"),("qwen3b","llava"),("qwen7b","qwen3b")]
    for a, b in pairs:
        A = [full[a][i] for i in ids]; Bm = [full[b][i] for i in ids]
        sg = best_threshold(A) - best_threshold(Bm)
        pg = paired_acc(A) - paired_acc(Bm)
        rng = random.Random(0); out = []
        for _ in range(2000):
            idx = [rng.randrange(len(ids)) for _ in range(len(ids))]
            sa = [A[j] for j in idx]; sb = [Bm[j] for j in idx]
            out.append((best_threshold(sa)-best_threshold(sb))
                       - (paired_acc(sa)-paired_acc(sb)))
        out.sort()
        lo, hi = out[50], out[1949]
        sig = "SIG" if lo > 0 or hi < 0 else "ns"
        na = dict((k, n) for k, n, _ in MODELS)
        print(f"{na[a][:9]+' - '+na[b][:9]:22s} {sg:+9.4f} {pg:+9.4f} {sg-pg:+10.4f}"
              f"  [{lo:+.4f},{hi:+.4f}] {sig}")

    print("\n=== Table: gap inflation by family, strongest vs weakest ===")
    for a, b in [("qwen7b","smolvlm2")]:
        for t in TYPES:
            tid = [i for i in ids if full[MODELS[0][0]][i]["type"] == t]
            A = [full[a][i] for i in tid]; Bm = [full[b][i] for i in tid]
            sg = best_threshold(A) - best_threshold(Bm)
            pg = paired_acc(A) - paired_acc(Bm)
            rng = random.Random(0); out = []
            for _ in range(2000):
                idx = [rng.randrange(len(tid)) for _ in range(len(tid))]
                sa = [A[j] for j in idx]; sb = [Bm[j] for j in idx]
                out.append((best_threshold(sa)-best_threshold(sb))
                           - (paired_acc(sa)-paired_acc(sb)))
            out.sort(); lo, hi = out[50], out[1949]
            sig = "SIG" if lo > 0 or hi < 0 else "ns"
            print(f"  {t:20s} single {sg:+.4f}  paired {pg:+.4f}  infl {sg-pg:+.4f}"
                  f"  [{lo:+.4f},{hi:+.4f}] {sig}")

    print("\n=== offset: variance share, sd, and corr(full,blind) by family ===")
    for k, name, _ in MODELS:
        off = [(full[k][i]["pos"] + full[k][i]["neg"]) / 2 for i in ids]
        allsc = [full[k][i]["pos"] for i in ids] + [full[k][i]["neg"] for i in ids]
        share = st.pvariance(off) / st.pvariance(allsc)
        print(f"{name:16s} share {share:.4f}  sd(b) {st.pstdev(off):6.3f}", end="")
        bl = [i for i in ids if i in blind[k]]
        ob = [(blind[k][i]["pos"] + blind[k][i]["neg"]) / 2 for i in bl]
        of = [(full[k][i]["pos"] + full[k][i]["neg"]) / 2 for i in bl]
        print(f"  pooled r {corr(of, ob):+.3f}")
        for t in TYPES:
            tb = [i for i in bl if full[k][i]["type"] == t]
            print(f"      {t:20s} r {corr([(full[k][i]['pos']+full[k][i]['neg'])/2 for i in tb],[(blind[k][i]['pos']+blind[k][i]['neg'])/2 for i in tb]):+.4f}  n={len(tb)}")


def corr(a, b):
    n = len(a)
    if n < 3: return float('nan')
    ma, mb = sum(a)/n, sum(b)/n
    va = sum((x-ma)**2 for x in a); vb = sum((x-mb)**2 for x in b)
    if va == 0 or vb == 0: return float('nan')
    return sum((x-ma)*(y-mb) for x, y in zip(a, b)) / math.sqrt(va*vb)


if __name__ == "__main__":
    main()
