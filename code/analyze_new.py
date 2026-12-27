"""
Analysis for the experiments added in response to review:
  R5  a wider model panel          runs/r5_models
  R6  a second benchmark           runs/r6_vg
  R9  prompt paraphrases           runs/r9_prompts
  R10 a readout with no Yes/No     runs/r9_prompts (genlp files)

Reads the files eval2.py writes, whose records carry a raw log-odds `s`.
Stdlib only.
"""
import json, os, math, random, sys, glob, collections

HERE = os.path.dirname(os.path.abspath(__file__))
EPS, B = 1e-12, 2000


def load_s(path):
    d = {}
    for line in open(path):
        r = json.loads(line)
        e = d.setdefault(r["pair_id"], {"type": r["type"]})
        e[r["which"]] = r["s"]
    return {k: (v["type"], v["true"], v["false"])
            for k, v in d.items() if "true" in v and "false" in v}


def load_p(path):
    d = {}
    for line in open(path):
        r = json.loads(line)
        p = min(max(r["p_yes"], EPS), 1 - EPS)
        e = d.setdefault(r["pair_id"], {"type": r["type"]})
        e[r["which"]] = math.log(p / (1 - p))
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


def scores(rows):
    """-> paired acc, single claim-level acc at tau*, per-item deficit vector"""
    tau = best_tau(rows)
    pr = [1.0 if lt > lf else 0.0 for lt, lf in rows]
    sc = [0.5 * ((lt >= tau) + (lf < tau)) for lt, lf in rows]
    return (sum(pr) / len(pr), sum(sc) / len(sc),
            [pr[i] - sc[i] for i in range(len(rows))], tau)


def ci(v, seed=0, B=B):
    n = len(v)
    r = random.Random(seed)
    bs = sorted(sum(v[r.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return bs[int(.025 * B)], bs[int(.975 * B)]


def spearman(x, y):
    def rank(a):
        o = sorted(range(len(a)), key=lambda i: a[i])
        r = [0.0] * len(a)
        for pos, i in enumerate(o):
            r[i] = pos + 1
        return r
    rx, ry = rank(x), rank(y)
    n = len(x)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((rx[i] - mx) * (ry[i] - my) for i in range(n))
    den = (sum((v - mx) ** 2 for v in rx) * sum((v - my) ** 2 for v in ry)) ** .5
    return num / den if den else 0.0


# --------------------------------------------------------------- R5
def r5(d):
    base = os.path.join(HERE, "results")
    panel = []
    old = [("Qwen2.5-VL-7B", "qwen25vl"), ("Qwen2.5-VL-3B", "qwen25vl3b"),
           ("LLaVA-OV-7B", "llava"), ("SmolVLM2-2.2B", "smolvlm2")]
    for name, tag in old:
        f = os.path.join(base, f"{tag}_full.jsonl")
        if os.path.exists(f):
            panel.append((name, load_p(f), os.path.join(base, f"{tag}_blind.jsonl")))
    for f in sorted(glob.glob(os.path.join(d, "*_full_yesno_T0.jsonl"))):
        tag = os.path.basename(f).split("_full")[0]
        panel.append((tag, load_s(f), f.replace("_full_", "_blind_")))
    if not panel:
        return
    ids = sorted(set.intersection(*[set(p[1]) for p in panel]))
    print("=" * 78)
    print(f"R5  MODEL PANEL, {len(panel)} readers, {len(ids)} shared items")
    print("=" * 78)
    print(f"  {'model':16s} {'single*':>8s} {'paired':>8s} {'deficit':>8s} "
          f"{'95% CI':>19s} {'blind':>7s}")
    rec = []
    for name, dat, bf in panel:
        rows = [(dat[i][1], dat[i][2]) for i in ids]
        pa, sa, dv, tau = scores(rows)
        c = ci(dv)
        bl = ""
        if os.path.exists(bf):
            bd = (load_p(bf) if bf.endswith(("_blind.jsonl",)) and "results" in bf
                  else load_s(bf))
            br = [(bd[i][1], bd[i][2]) for i in ids if i in bd]
            if br:
                bl = f"{sum(1 for lt, lf in br if lt > lf)/len(br):.3f}"
        print(f"  {name:16s} {sa:8.4f} {pa:8.4f} {pa-sa:+8.4f} "
              f"[{c[0]:+.4f},{c[1]:+.4f}] {bl:>7s}")
        rec.append((name, pa, pa - sa, dv))
    rho = spearman([r[1] for r in rec], [r[2] for r in rec])
    print(f"\n  Spearman(paired accuracy, deficit) over {len(rec)} readers: "
          f"{rho:+.3f}")
    print("  pairwise inflation, Holm-corrected over all comparisons:")
    out = []
    for a in range(len(rec)):
        for b in range(a + 1, len(rec)):
            A, Bn = rec[a], rec[b]
            if A[1] < Bn[1]:
                A, Bn = Bn, A
            inf = [Bn[3][k] - A[3][k] for k in range(len(ids))]
            th = sum(inf) / len(inf)
            r = random.Random(5)
            bs = sorted(sum(inf[r.randrange(len(inf))] for _ in range(len(inf)))
                        / len(inf) for _ in range(B))
            p = 2 * min(sum(1 for x in bs if x <= 0),
                        sum(1 for x in bs if x >= 0)) / B
            out.append((A[0], Bn[0], A[1] - Bn[1], th, bs[50], bs[1949],
                        max(p, 1.0 / B)))
    order = sorted(range(len(out)), key=lambda k: out[k][6])
    mx = 0.0
    sig = 0
    for r_, k in enumerate(order):
        adj = min(1.0, out[k][6] * (len(out) - r_))
        mx = max(mx, adj)
        if mx < 0.05:
            sig += 1
        A, Bn, gap, th, lo_, hi, _ = out[k]
        if mx < 0.05 or r_ < 12:
            print(f"    {A:14s} - {Bn:14s} ability gap {gap:+.3f}  "
                  f"inflation {th:+.4f} [{lo_:+.4f},{hi:+.4f}]  "
                  f"p_holm {mx:.4f}")
    print(f"    ({sig} of {len(out)} comparisons significant after Holm)")


# --------------------------------------------------------------- R6
def r6(d):
    fs = sorted(glob.glob(os.path.join(d, "*_full_yesno_T0.jsonl")))
    if not fs:
        return
    dat = {os.path.basename(f).split("_full")[0]: load_s(f) for f in fs}
    ids = sorted(set.intersection(*[set(v) for v in dat.values()]))
    typ = {i: list(dat.values())[0][i][0] for i in ids}
    print("\n" + "=" * 78)
    print(f"R6  SECOND BENCHMARK (Visual Genome), {len(ids)} items, "
          f"{len(dat)} readers")
    print("=" * 78)
    print(f"  {'model':16s} {'single*':>8s} {'paired':>8s} {'deficit':>8s} "
          f"{'95% CI':>19s} {'blind':>7s}")
    rec = {}
    for name, v in dat.items():
        rows = [(v[i][1], v[i][2]) for i in ids]
        pa, sa, dv, tau = scores(rows)
        c = ci(dv)
        bf = os.path.join(d, f"{name}_blind_yesno_T0.jsonl")
        bl = ""
        if os.path.exists(bf):
            bd = load_s(bf)
            br = [(bd[i][1], bd[i][2]) for i in ids if i in bd]
            if br:
                bl = f"{sum(1 for lt, lf in br if lt > lf)/len(br):.3f}"
        print(f"  {name:16s} {sa:8.4f} {pa:8.4f} {pa-sa:+8.4f} "
              f"[{c[0]:+.4f},{c[1]:+.4f}] {bl:>7s}")
        rec[name] = (pa, sa, dv)
    for fam in sorted(set(typ.values())):
        sub = [i for i in ids if typ[i] == fam]
        line = f"  [{fam:17s} n={len(sub):4d}]"
        for name, v in dat.items():
            rows = [(v[i][1], v[i][2]) for i in sub]
            pa, sa, dv, _ = scores(rows)
            line += f"  {name}: {sa:.3f}/{pa:.3f}"
        print(line)
    names = sorted(rec, key=lambda k: -rec[k][0])
    if len(names) >= 2:
        A, Bn = names[0], names[-1]
        inf = [rec[Bn][2][k] - rec[A][2][k] for k in range(len(ids))]
        th = sum(inf) / len(inf)
        c = ci(inf, 3)
        gs = rec[A][1] - rec[Bn][1]
        gp = rec[A][0] - rec[Bn][0]
        print(f"\n  {A} vs {Bn}: single gap {gs:+.4f}, paired gap {gp:+.4f}, "
              f"inflation {th:+.4f} [{c[0]:+.4f},{c[1]:+.4f}]"
              + (f", rel {100*th/gp:.1f}%" if abs(gp) > 1e-3 else ""))


# --------------------------------------------------------------- R9 / R10
def r9(d):
    fs = sorted(glob.glob(os.path.join(d, "pr_*_full_yesno_T*.jsonl")))
    base = os.path.join(HERE, "results")
    if fs:
        print("\n" + "=" * 78)
        print("R9  PROMPT PARAPHRASES (T4 has the polarity reversed)")
        print("=" * 78)
        by = collections.defaultdict(dict)
        for f in fs:
            b = os.path.basename(f)[:-6]
            tag = b.split("_full")[0]
            tpl = b.split("_")[-1]
            by[tag][tpl] = load_s(f)
        for tag, m in sorted(by.items()):
            tpls = sorted(m)
            ids = sorted(set.intersection(*[set(m[t]) for t in tpls]))
            print(f"  {tag}  ({len(ids)} items)")
            print(f"    {'template':10s} {'single*':>8s} {'paired':>8s} "
                  f"{'deficit':>8s} {'95% CI':>19s}")
            for t in tpls:
                rows = [(m[t][i][1], m[t][i][2]) for i in ids]
                pa, sa, dv, _ = scores(rows)
                c = ci(dv)
                print(f"    {t:10s} {sa:8.4f} {pa:8.4f} {pa-sa:+8.4f} "
                      f"[{c[0]:+.4f},{c[1]:+.4f}]")
    gs = sorted(glob.glob(os.path.join(d, "gen_*_full_genlp_T0.jsonl")))
    if gs:
        print("\n" + "=" * 78)
        print("R10 A READOUT WITH NO YES/NO TOKEN")
        print("    score = mean log-probability of the claim as the answer")
        print("=" * 78)
        print(f"  {'model':16s} {'single*':>8s} {'paired':>8s} {'deficit':>8s} "
              f"{'95% CI':>19s} {'sd(b)':>7s}")
        for f in gs:
            tag = os.path.basename(f).split("_full")[0]
            v = load_s(f)
            ids = sorted(v)
            rows = [(v[i][1], v[i][2]) for i in ids]
            pa, sa, dv, _ = scores(rows)
            c = ci(dv)
            bb = [0.5 * (lt + lf) for lt, lf in rows]
            mb = sum(bb) / len(bb)
            sd = (sum((x - mb) ** 2 for x in bb) / len(bb)) ** .5
            print(f"  {tag:16s} {sa:8.4f} {pa:8.4f} {pa-sa:+8.4f} "
                  f"[{c[0]:+.4f},{c[1]:+.4f}] {sd:7.3f}")


if __name__ == "__main__":
    R = os.path.join(HERE, "results")
    r5(os.path.join(R, "r5_models"))
    r6(os.path.join(R, "r6_vg"))
    r9(os.path.join(R, "r9_prompts"))
