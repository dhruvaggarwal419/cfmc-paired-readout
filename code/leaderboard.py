"""The leaderboard a reader would actually publish, scored both ways.

Reviewer 10 asked for the consequence of the paper's measurement result to be
shown as a leaderboard rather than described.  This script ranks all eleven
readers under the single-claim protocol (best global threshold, fitted
optimistically on the test data, which is the most favourable version of that
protocol) and under the paired protocol, and reports where the two orders
disagree and by how much the reported gaps move.
"""
import json, math, os, random, collections

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
RND = random.Random(0)
B = 4000

NAMES = {
    "qwen25vl":   ("Qwen2.5-VL-7B",  "results/qwen25vl_full.jsonl"),
    "qwen25vl3b": ("Qwen2.5-VL-3B",  "results/qwen25vl3b_full.jsonl"),
    "llava":      ("LLaVA-OV-7B",    "results/llava_full.jsonl"),
    "smolvlm2":   ("SmolVLM2-2.2B",  "results/smolvlm2_full.jsonl"),
    "qwen2vl7b":  ("Qwen2-VL-7B",    "results/r5_models/qwen2vl7b_full_yesno_T0.jsonl"),
    "qwen2vl2b":  ("Qwen2-VL-2B",    "results/r5_models/qwen2vl2b_full_yesno_T0.jsonl"),
    "llava15_7b": ("LLaVA-1.5-7B",   "results/r5_models/llava15_7b_full_yesno_T0.jsonl"),
    "smolvlm22b": ("SmolVLM-2.2B",   "results/r5_models/smolvlm22b_full_yesno_T0.jsonl"),
    "llavaov05b": ("LLaVA-OV-0.5B",  "results/r5_models/llavaov05b_full_yesno_T0.jsonl"),
    "smolvlm500m":("SmolVLM-500M",   "results/r5_models/smolvlm500m_full_yesno_T0.jsonl"),
    "smolvlm256m":("SmolVLM-256M",   "results/r5_models/smolvlm256m_full_yesno_T0.jsonl"),
}
ROOT = os.path.dirname(os.path.abspath(__file__))


def load(path):
    """-> {pair_id: (logit_true, logit_false)}.  Handles p_yes and s files."""
    d = collections.defaultdict(dict)
    for ln in open(os.path.join(ROOT, path)):
        r = json.loads(ln)
        if "s" in r:
            v = r["s"]
        else:
            p = max(min(r["p_yes"], 1 - 1e-12), 1e-12)
            v = math.log(p / (1 - p))
        d[r["pair_id"]][r["which"]] = v
    return {k: (v["true"], v["false"])
            for k, v in d.items() if "true" in v and "false" in v}


def single_best(vals):
    """Best achievable accuracy from one global threshold on the logit."""
    pts = [(a, 1) for a, _ in vals] + [(b, 0) for _, b in vals]
    pts.sort(key=lambda z: z[0])
    n = len(pts)
    run = best = sum(1 for _, y in pts if y == 1)
    for i, (x, y) in enumerate(pts):
        run += -1 if y == 1 else 1
        if i + 1 < n and pts[i + 1][0] == x:
            continue
        best = max(best, run)
    return best / n


def paired(vals):
    return sum(1 for a, b in vals if a > b) / len(vals)


def main():
    data = {k: load(p) for k, (_, p) in NAMES.items()}
    common = sorted(set.intersection(*(set(d) for d in data.values())))
    print(f"shared items: {len(common)}\n")
    V = {k: [data[k][i] for i in common] for k in data}
    rows = []
    for k in data:
        rows.append((NAMES[k][0], single_best(V[k]), paired(V[k])))

    s_rank = sorted(rows, key=lambda r: -r[1])
    p_rank = sorted(rows, key=lambda r: -r[2])
    s_pos = {r[0]: i + 1 for i, r in enumerate(s_rank)}
    p_pos = {r[0]: i + 1 for i, r in enumerate(p_rank)}

    print("=" * 76)
    print("THE SAME ELEVEN READERS, RANKED BOTH WAYS")
    print("=" * 76)
    print(f"  {'#':>2} {'single-claim':22s} {'acc':>7}   "
          f"{'#':>2} {'paired':22s} {'acc':>7}")
    for i in range(len(rows)):
        a, b = s_rank[i], p_rank[i]
        print(f"  {i+1:2d} {a[0]:22s} {a[1]:7.4f}   "
              f"{i+1:2d} {b[0]:22s} {b[2]:7.4f}")

    print("\n  rank changes:")
    moved = [(n, s_pos[n], p_pos[n]) for n in s_pos if s_pos[n] != p_pos[n]]
    if not moved:
        print("    none -- the order is identical under both protocols")
    for n, a, b in sorted(moved, key=lambda z: z[1]):
        print(f"    {n:22s} {a} -> {b}  ({'up' if b<a else 'down'} {abs(a-b)})")

    print("\n" + "=" * 76)
    print("HOW MUCH THE REPORTED GAP MOVES, for every pair (Holm-corrected)")
    print("=" * 76)
    names = [r[0] for r in rows]
    key = {NAMES[k][0]: k for k in NAMES}
    out = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            A, Bn = names[i], names[j]
            va, vb = V[key[A]], V[key[Bn]]
            sg = single_best(va) - single_best(vb)
            pg = paired(va) - paired(vb)
            n = len(common)
            res = []
            for _ in range(B):
                idx = [RND.randrange(n) for _ in range(n)]
                sa = [va[t] for t in idx]; sb = [vb[t] for t in idx]
                res.append((paired(sa) - paired(sb))
                           - (single_best(sa) - single_best(sb)))
            res.sort()
            lo, hi = res[int(.025 * B)], res[int(.975 * B) - 1]
            p = 2 * min(sum(1 for x in res if x <= 0),
                        sum(1 for x in res if x >= 0)) / B
            out.append((A, Bn, sg, pg, pg - sg, lo, hi, p))
    out.sort(key=lambda z: z[7])
    m = len(out)
    print(f"  {m} comparisons; Holm threshold for the k-th is 0.05/({m}-k+1)")
    nsig = 0
    for rank, (A, Bn, sg, pg, infl, lo, hi, p) in enumerate(out):
        thr = 0.05 / (m - rank)
        ok = p <= thr
        if ok:
            nsig += 1
        else:
            break
    print(f"  Holm-significant inflations: {nsig} of {m}\n")
    print(f"  {'pair':44s} {'single':>8} {'paired':>8} {'shift':>9}")
    for A, Bn, sg, pg, infl, lo, hi, p in out[:nsig]:
        d = "HIDES" if infl > 0 else "EXAGGERATES"
        print(f"  {A+' - '+Bn:44s} {sg:+8.4f} {pg:+8.4f} {infl:+9.4f}  "
              f"[{lo:+.4f},{hi:+.4f}] single-claim {d}")
    rev = [o for o in out[:nsig] if o[4] < 0]
    print(f"\n  of the {nsig} significant shifts, {nsig-len(rev)} are cases where the "
          f"single-claim protocol")
    print(f"  UNDERSTATES the true gap and {len(rev)} where it OVERSTATES it.")


if __name__ == "__main__":
    main()
