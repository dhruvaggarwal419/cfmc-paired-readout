"""
R8: sensitivity of the quantity family to the 0.5%-of-image area filter used
when its labels were made, and to COCO's crowd regions.

For each quantity item we know the count the claim asserts.  We recount the
annotated instances at five area thresholds and ask whether the asserted count
survives.  Then we re-run the headline comparison on the subsets that survive.
"""
import json, os, math, random, re

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
MODELS = [("Qwen2.5-VL-7B", "qwen25vl"), ("Qwen2.5-VL-3B", "qwen25vl3b"),
          ("LLaVA-OV-7B", "llava"), ("SmolVLM2-2.2B", "smolvlm2")]
THR = ["0.0", "0.002", "0.005", "0.01", "0.02"]
EPS, B = 1e-12, 10000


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


def deficit_vec(rows, tau):
    out = []
    for lt, lf in rows:
        pr = 1.0 if lt > lf else 0.0
        sc = 0.5 * ((lt >= tau) + (lf < tau))
        out.append(pr - sc)
    return out


def main():
    # asserted count for each quantity item, read back out of the claim text
    bench = {}
    for line in open(os.path.join(RES, "bench_items.jsonl")):
        it = json.loads(line)
        bench[it["pair_id"]] = it
    audit = {json.loads(l)["pair_id"]: json.loads(l)
             for l in open(os.path.join(RES, "count_audit.jsonl"))}

    asserted = {}
    for pid, a in audit.items():
        m = re.search(r"\b(?:are|is)\s+(?:exactly\s+)?(\w+)\b",
                      bench[pid]["claim_true"])
        words = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
                 "six": 6, "seven": 7, "eight": 8, "nine": 9}
        if m and m.group(1) in words:
            asserted[pid] = words[m.group(1)]
        elif m and m.group(1).isdigit():
            asserted[pid] = int(m.group(1))
    # fall back on the 0.5% count, which is how the labels were made
    for pid, a in audit.items():
        asserted.setdefault(pid, a["counts"]["0.005"])

    print(f"quantity items audited: {len(audit)}")
    print(f"asserted count recovered from the claim text for "
          f"{sum(1 for p in asserted if p in audit)} of them\n")

    print("=" * 70)
    print("R8  DOES THE ASSERTED COUNT SURVIVE A DIFFERENT AREA FILTER?")
    print("=" * 70)
    surv = {}
    for t in THR:
        ok = [p for p, a in audit.items() if a["counts"][t] == asserted[p]]
        surv[t] = set(ok)
        print(f"  area >= {float(t)*100:5.2f}% of image : "
              f"{len(ok):4d}/{len(audit)} items keep their label "
              f"({100*len(ok)/len(audit):5.1f}%)")
    nocrowd = {p for p, a in audit.items() if not a["crowd"]}
    nocrowd_cat = {p for p, a in audit.items() if not a["crowd_cat"]}
    print(f"  images with no COCO crowd region at all       : "
          f"{len(nocrowd)}/{len(audit)}")
    print(f"  no crowd region of the counted category        : "
          f"{len(nocrowd_cat)}/{len(audit)}")
    allthr = set.intersection(*[surv[t] for t in THR]) & nocrowd
    print(f"  survives every threshold AND has no crowd      : "
          f"{len(allthr)}/{len(audit)}")

    # ------------------------------------------------- re-run the headline
    data = {name: load(tag) for name, tag in MODELS}
    ids = sorted(set.intersection(*[set(d) for d in data.values()]))
    qt = [i for i in ids if data[MODELS[0][0]][i][0] == "quantity"]
    rest = [i for i in ids if data[MODELS[0][0]][i][0] != "quantity"]
    print(f"\n  benchmark: {len(rest)} non-quantity + {len(qt)} quantity items")

    subsets = [("all items", ids),
               ("drop quantity entirely", rest)]
    for t in ("0.0", "0.002", "0.01", "0.02"):
        keep = rest + [i for i in qt if i in surv[t]]
        subsets.append((f"quantity relabelled at {float(t)*100:.1f}%", keep))
    subsets.append(("quantity, no crowd region",
                    rest + [i for i in qt if i in nocrowd]))
    subsets.append(("quantity, strictest subset", rest + sorted(allthr)))

    print("\n" + "=" * 70)
    print("R8  HEADLINE INFLATION ON EACH SUBSET "
          "(Qwen2.5-VL-7B vs SmolVLM2-2.2B)")
    print("=" * 70)
    print(f"  {'subset':34s} {'n':>5s} {'infl':>8s} {'95% CI':>19s}")
    rng = random.Random(99)
    for label, keep in subsets:
        keep = sorted(set(keep))
        m = len(keep)
        taus, vecs = {}, {}
        for name, _ in MODELS:
            rows = [(data[name][i][1], data[name][i][2]) for i in keep]
            taus[name] = best_tau(rows)
            vecs[name] = deficit_vec(rows, taus[name])
        A, Bn = "Qwen2.5-VL-7B", "SmolVLM2-2.2B"
        infl = [vecs[Bn][k] - vecs[A][k] for k in range(m)]
        th = sum(infl) / m
        bs = sorted(sum(infl[rng.randrange(m)] for _ in range(m)) / m
                    for _ in range(2000))
        print(f"  {label:34s} {m:5d} {th:+8.4f} "
              f"[{bs[50]:+.4f},{bs[1949]:+.4f}]")


if __name__ == "__main__":
    main()
