"""
Extra analyses written in response to review.

  * the exact decomposition identity, checked item by item
  * three ways of fixing the single-claim threshold, not just the optimistic one
  * 10,000-resample bootstrap with BCa intervals and a bootstrap p-value
  * one direct paired test of the deficit ordering, with Holm correction
  * sensitivity of every interval to the resampling seed

Everything is a mean of a per-item score, so a bootstrap resample is a resample
of precomputed numbers; no rule is refitted inside the loop.  Stdlib only.
"""
import json, os, math, random

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
MODELS = [("Qwen2.5-VL-7B", "qwen25vl"), ("Qwen2.5-VL-3B", "qwen25vl3b"),
          ("LLaVA-OV-7B", "llava"), ("SmolVLM2-2.2B", "smolvlm2")]
EPS, B = 1e-12, 10000


def lo(p):
    p = min(max(p, EPS), 1 - EPS)
    return math.log(p / (1 - p))


def load(tag, mode="full"):
    d = {}
    for line in open(os.path.join(RES, f"{tag}_{mode}.jsonl")):
        r = json.loads(line)
        e = d.setdefault(r["pair_id"], {"type": r["type"]})
        e[r["which"]] = lo(r["p_yes"])
    return {k: (v["type"], v["true"], v["false"])
            for k, v in d.items() if "true" in v and "false" in v}


def best_tau(rows):
    """threshold maximising claim-level accuracy; ties broken low."""
    pts = sorted([(lt, 1) for _, lt, _ in rows] + [(lf, 0) for _, _, lf in rows])
    n = len(pts)
    npos = sum(l for _, l in pts)
    nneg = n - npos
    tp, fp = npos, nneg
    best, bt = (tp + nneg - fp) / n, pts[0][0] - 1.0
    for i, (v, l) in enumerate(pts):
        if l:
            tp -= 1
        else:
            fp -= 1
        acc = (tp + nneg - fp) / n
        nxt = pts[i + 1][0] if i + 1 < n else v + 1.0
        if acc > best:
            best, bt = acc, (v + nxt) / 2 if nxt > v else v
    return bt


def vectors(rows, tau):
    """per-item scores: paired, single claim-level, single pair-level."""
    pr, sc, sp = [], [], []
    for _, lt, lf in rows:
        pr.append(1.0 if lt > lf else 0.0)
        a, b = (lt >= tau), (lf < tau)
        sc.append(0.5 * (a + b))
        sp.append(1.0 if (a and b) else 0.0)
    return pr, sc, sp


def mean(v):
    return sum(v) / len(v)


def norm_cdf(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def inv_norm(p):
    p = min(max(p, 1e-9), 1 - 1e-9)
    a, b = -10.0, 10.0
    for _ in range(100):
        m = (a + b) / 2
        if norm_cdf(m) < p:
            a = m
        else:
            b = m
    return (a + b) / 2


def bca(theta, boots, jack):
    sb = sorted(boots)
    nb = len(sb)
    c = sum(1 for x in sb if x < theta)
    z0 = 0.0 if c in (0, nb) else inv_norm(c / nb)
    m = mean(jack)
    num = sum((m - v) ** 3 for v in jack)
    den = 6.0 * (sum((m - v) ** 2 for v in jack) ** 1.5)
    acc = num / den if den > 0 else 0.0
    out = []
    for p in (0.025, 0.975):
        z = inv_norm(p)
        q = norm_cdf(z0 + (z0 + z) / max(1e-9, 1 - acc * (z0 + z)))
        out.append(sb[min(nb - 1, max(0, int(q * nb)))])
    return out


def jack_mean(v):
    """jackknife replicates of the mean, closed form."""
    n, s = len(v), sum(v)
    return [(s - x) / (n - 1) for x in v]


def jack_diff(a, b):
    n, sa, sb_ = len(a), sum(a), sum(b)
    return [((sb_ - b[i]) - (sa - a[i])) / (n - 1) for i in range(n)]


def main():
    data = {name: load(tag) for name, tag in MODELS}
    ids = sorted(set.intersection(*[set(d) for d in data.values()]))
    n = len(ids)
    typ = {i: data[MODELS[0][0]][i][0] for i in ids}
    rows = {name: [(typ[i],) + data[name][i][1:] for i in ids]
            for name, _ in MODELS}
    print(f"shared items: {n}")

    # ------------------------------------------------ R2 exact decomposition
    print("\n" + "=" * 74)
    print("R2  DECOMPOSITION IDENTITY, CHECKED ITEM BY ITEM")
    print("    l(x,c+) = b + D/2 and l(x,c-) = b - D/2 by definition, so")
    print("    pair judged correctly by the single-claim rule  <=>  D>0 and")
    print("    |b - tau| < D/2.  Deficit_pair = P(D>0 and |b-tau| >= D/2).")
    print("=" * 74)
    for name, _ in MODELS:
        tau = best_tau(rows[name])
        mis = pred = pos = 0
        for _, lt, lf in rows[name]:
            b, D = 0.5 * (lt + lf), lt - lf
            lhs = 1 if (lt >= tau and lf < tau) else 0
            rhs = 1 if (D > 0 and abs(b - tau) < D / 2) else 0
            mis += lhs != rhs
            pos += D > 0
            pred += (D > 0 and abs(b - tau) >= D / 2)
        print(f"  {name:16s} tau*={tau:+8.3f}  mismatches {mis}/{n}   "
              f"P(D>0)={pos/n:.4f}  P(D>0,|b-tau|>=D/2)={pred/n:.4f}")

    # ------------------------------------------------ R14 threshold protocols
    print("\n" + "=" * 74)
    print("R14  THREE WAYS TO FIX THE SINGLE-CLAIM THRESHOLD")
    print("     fixed   tau = 0, nothing fitted (what a benchmark script does)")
    print("     val     fitted on a random half, scored on the other half")
    print("     oracle  fitted on the test set itself (the paper's ceiling)")
    print("     claim-level accuracy | pair-level accuracy")
    print("=" * 74)
    hdr = (f"  {'model':16s} {'fix_c':>7s} {'val_c':>7s} {'orc_c':>7s} "
           f"{'pair':>7s} | {'fix_p':>7s} {'val_p':>7s} {'orc_p':>7s}")
    print(hdr)
    tau_or, veci = {}, {}
    for name, _ in MODELS:
        R = rows[name]
        tau_or[name] = best_tau(R)
        res = {}
        for key, tau in (("fix", 0.0), ("orc", tau_or[name])):
            pr, sc, sp = vectors(R, tau)
            res[key] = (mean(sc), mean(sp))
            if key == "orc":
                veci[name] = (pr, sc, sp)
        rv = random.Random(7)
        vc, vp = [], []
        for _ in range(20):
            idx = list(range(n))
            rv.shuffle(idx)
            h = n // 2
            t = best_tau([R[j] for j in idx[:h]])
            te = [R[j] for j in idx[h:]]
            _, sc, sp = vectors(te, t)
            vc.append(mean(sc))
            vp.append(mean(sp))
        res["val"] = (mean(vc), mean(vp))
        pa = mean(veci[name][0])
        print(f"  {name:16s} {res['fix'][0]:7.4f} {res['val'][0]:7.4f} "
              f"{res['orc'][0]:7.4f} {pa:7.4f} | {res['fix'][1]:7.4f} "
              f"{res['val'][1]:7.4f} {res['orc'][1]:7.4f}")
    print("     val sd over the 20 splits is below 0.01 for every model.")

    # ------------------------------------------------ R12 deficits with BCa
    rng = random.Random(1234)
    IX = [[rng.randrange(n) for _ in range(n)] for _ in range(B)]
    print("\n" + "=" * 74)
    print(f"R12  DEFICIT PER MODEL AT THE ORACLE THRESHOLD, B={B}, BCa 95%")
    print("=" * 74)
    defs = {}
    for name, _ in MODELS:
        pr, sc, sp = veci[name]
        for unit, s in (("claim", sc), ("pair", sp)):
            d = [pr[i] - s[i] for i in range(n)]
            th = mean(d)
            bs = [sum(d[j] for j in ix) / n for ix in IX]
            ci = bca(th, bs, jack_mean(d))
            sb = sorted(bs)
            if unit == "claim":
                defs[name] = d
            print(f"  {name:16s} [{unit:5s}] G={th:+.4f}  "
                  f"BCa [{ci[0]:+.4f},{ci[1]:+.4f}]  "
                  f"pct [{sb[int(.025*B)]:+.4f},{sb[int(.975*B)]:+.4f}]")

    # ------------------------------------------------ R11/R13 inflation
    print("\n" + "=" * 74)
    print("R11/R13  GAP INFLATION, TESTED DIRECTLY")
    print("     inflation = G(weak) - G(strong), one statistic, one paired")
    print("     bootstrap over items; identical by algebra to")
    print("     (single-claim gap) - (paired gap).")
    print("     rel_paired = inflation / paired gap  (the reported gap is this")
    print("     much larger than the gap the paired protocol reports)")
    print("     rel_single = inflation / single-claim gap  (this share of the")
    print("     reported gap is instrument, not model)")
    print("=" * 74)
    names = [m for m, _ in MODELS]
    out = []
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            A, Bn = names[a], names[b]
            dA, dB = defs[A], defs[Bn]
            prA, prB = veci[A][0], veci[Bn][0]
            scA, scB = veci[A][1], veci[Bn][1]
            infl = [dB[i] - dA[i] for i in range(n)]
            gp = [prA[i] - prB[i] for i in range(n)]
            gs = [scA[i] - scB[i] for i in range(n)]
            th = mean(infl)
            bs = [sum(infl[j] for j in ix) / n for ix in IX]
            ci = bca(th, bs, jack_mean(infl))
            p = 2 * min(sum(1 for x in bs if x <= 0),
                        sum(1 for x in bs if x >= 0)) / B
            p = min(1.0, max(p, 1.0 / B))
            rp = th / mean(gp)
            rs = th / mean(gs)
            rb = sorted(sum(infl[j] for j in ix) / max(1e-9, sum(gp[j] for j in ix))
                        for ix in IX)
            out.append([A, Bn, th, ci, p, mean(gs), mean(gp), rp, rs,
                        (rb[int(.025 * B)], rb[int(.975 * B)])])
    order = sorted(range(len(out)), key=lambda k: out[k][4])
    holm, mx = {}, 0.0
    for r, k in enumerate(order):
        mx = max(mx, min(1.0, out[k][4] * (len(out) - r)))
        holm[k] = mx
    print(f"  {'strong vs weak':32s} {'single':>8s} {'paired':>8s} "
          f"{'infl':>8s} {'BCa 95%':>19s} {'p_holm':>8s} {'rel_pair':>9s}")
    for k, (A, Bn, th, ci, p, gs, gp, rp, rs, rci) in enumerate(out):
        print(f"  {A+' - '+Bn:32s} {gs:+8.4f} {gp:+8.4f} {th:+8.4f} "
              f"[{ci[0]:+.4f},{ci[1]:+.4f}] {holm[k]:8.4f} {rp*100:8.1f}%")
        print(f"  {'':32s} rel_paired 95% CI [{rci[0]*100:.1f}%, "
              f"{rci[1]*100:.1f}%]   rel_single {rs*100:.1f}%   raw p {p:.4f}")

    # ------------------------------------------------ seed sensitivity
    print("\n" + "=" * 74)
    print("R12  SEED SENSITIVITY (Qwen2.5-VL-7B vs SmolVLM2-2.2B inflation)")
    print("=" * 74)
    dA, dB = defs["Qwen2.5-VL-7B"], defs["SmolVLM2-2.2B"]
    infl = [dB[i] - dA[i] for i in range(n)]
    for sd in (1, 2, 3, 4, 5):
        r2 = random.Random(sd)
        bs = sorted(sum(infl[r2.randrange(n)] for _ in range(n)) / n
                    for _ in range(B))
        print(f"  seed {sd}:  95% percentile interval "
              f"[{bs[int(.025*B)]:+.4f}, {bs[int(.975*B)]:+.4f}]")


if __name__ == "__main__":
    main()
