"""How much label error would it take to erase the deficit?

We did not run a human annotation study, so we cannot certify that every
"false" claim in the benchmark is false to a human eye.  COCO's annotations are
incomplete, and an object we believe absent may simply be unannotated.  What we
can do is bound the damage: corrupt a fraction p of items in the way that
annotation error would corrupt them, and find the p at which the measured
deficit stops being distinguishable from zero.

Corruption model.  If an item's "false" claim is in fact true, then both claims
are true, the item has no correct answer under the paired protocol, and the
model's response to it is uninformative.  We implement that as: for a random
fraction p of items, the paired comparison is scored as a coin flip, and the
single-claim protocol is scored with both claims labelled positive.  This is
deliberately pessimistic -- a real annotation error does not usually randomise
the model's behaviour, it just mislabels it.
"""
import json, math, os, random, collections

ROOT = os.path.dirname(os.path.abspath(__file__))
B = 2000
MODELS = {
    "Qwen2.5-VL-7B": "results/qwen25vl_full.jsonl",
    "Qwen2.5-VL-3B": "results/qwen25vl3b_full.jsonl",
    "LLaVA-OV-7B":   "results/llava_full.jsonl",
    "SmolVLM2-2.2B": "results/smolvlm2_full.jsonl",
}


def load(path):
    d = collections.defaultdict(dict)
    meta = {}
    for ln in open(os.path.join(ROOT, path)):
        r = json.loads(ln)
        v = r["s"] if "s" in r else math.log(
            max(min(r["p_yes"], 1 - 1e-12), 1e-12) /
            (1 - max(min(r["p_yes"], 1 - 1e-12), 1e-12)))
        d[r["pair_id"]][r["which"]] = v
        meta[r["pair_id"]] = r.get("type")
    return ({k: (v["true"], v["false"])
             for k, v in d.items() if "true" in v and "false" in v}, meta)


def single_best(vals, corrupt=None):
    """Best global threshold.  Corrupted items contribute two positives."""
    pts = []
    for i, (a, b) in enumerate(vals):
        if corrupt and i in corrupt:
            pts += [(a, 1), (b, 1)]        # both claims actually true
        else:
            pts += [(a, 1), (b, 0)]
    pts.sort(key=lambda z: z[0])
    n = len(pts)
    run = best = sum(1 for _, y in pts if y == 1)
    for i, (x, y) in enumerate(pts):
        run += -1 if y == 1 else 1
        if i + 1 < n and pts[i + 1][0] == x:
            continue
        best = max(best, run)
    return best / n


def paired(vals, corrupt=None, rnd=None):
    ok = 0
    for i, (a, b) in enumerate(vals):
        if corrupt and i in corrupt:
            ok += 1 if rnd.random() < 0.5 else 0     # no correct answer exists
        else:
            ok += 1 if a > b else 0
    return ok / len(vals)


def main():
    print("Deficit (paired - best single threshold) as a fraction p of items")
    print("is assumed mislabelled.  Deficit is quoted with a 95% interval over")
    print("the corruption draw.\n")
    print(f"  {'model':16s} {'p=0':>8} {'p=.05':>8} {'p=.10':>8} "
          f"{'p=.20':>8} {'p=.30':>8} {'p=.40':>8}")
    grid = [0.0, 0.05, 0.10, 0.20, 0.30, 0.40]
    breaks = {}
    for name, path in MODELS.items():
        d, _ = load(path)
        vals = [d[k] for k in sorted(d)]
        n = len(vals)
        row = []
        for p in grid:
            rnd = random.Random(7)
            if p == 0:
                row.append((paired(vals) - single_best(vals), 0.0, 0.0))
                continue
            ds = []
            for _ in range(60):
                corrupt = set(rnd.sample(range(n), int(round(p * n))))
                ds.append(paired(vals, corrupt, rnd) -
                          single_best(vals, corrupt))
            ds.sort()
            row.append((sum(ds) / len(ds), ds[1], ds[-2]))
        print(f"  {name:16s} " + " ".join(f"{m:+8.4f}" for m, _, _ in row))
        # finer search for the break-even p
        lo, hi = 0.0, 0.9
        for _ in range(16):
            mid = (lo + hi) / 2
            rnd = random.Random(11)
            ds = []
            for _ in range(60):
                corrupt = set(rnd.sample(range(n), int(round(mid * n))))
                ds.append(paired(vals, corrupt, rnd) -
                          single_best(vals, corrupt))
            ds.sort()
            if ds[1] > 0:
                lo = mid
            else:
                hi = mid
        breaks[name] = lo
    print("\n  Fraction of items that would have to be mislabelled before the")
    print("  deficit's lower bound reaches zero:")
    for k, v in breaks.items():
        print(f"    {k:16s} {v:.1%}")
    print("\n  For comparison, the blind-audit accuracy on this benchmark is")
    print("  0.43-0.51 across readers, i.e. indistinguishable from chance,")
    print("  which bounds how much text-only signal the labels can carry.")


if __name__ == "__main__":
    main()
