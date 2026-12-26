"""
CFMC pilot builder v1 — rebuilt after the v0 shortcut audit failed.

What v0's blind (no-image) paired readout showed, on 1200 pairs with
Qwen2.5-VL-7B:
    object_swap       blind preference 0.276   <- 72% solvable with NO image
    quantity          blind preference 0.655   <- 66% solvable with NO image
    spatial_relation  blind preference 0.516   <- clean
A blind score far from 0.50 in EITHER direction is a leak: the item is decidable
from the claim alone. v0 leaked twice.

Causes and fixes:
  object_swap  v0 took the true object at random from the image and the false
               object as the best co-occurring absent category.  The false word
               therefore tended to be the more typical/frequent one, and the
               model's language prior preferred it.  v1 matches the two words on
               corpus log-frequency AND alternates which side is the more
               frequent one, so the frequency cue carries no label information.
  quantity     v0 drew the false count from a wider support than the true count
               (true in 2..6, false in 1..8), so the number alone was
               informative.  v1 forces both counts into the same support and
               assigns false counts so that their histogram EQUALS the histogram
               of the true counts.  The number then carries no label information
               by construction.
  (v0 also recorded freq_true from a second, independent random draw rather than
   from the object actually used — fixed here.)
"""
import json, os, random, argparse, collections, math

TPL_OBJ = "There is a {obj} in this image."
TPL_SPA = "The {a} is to the {rel} of the {b}."
TPL_QTY = "There are exactly {n} {obj_plural} in this image."

QTY_SUPPORT = (2, 3, 4, 5, 6)      # same support for true and false counts


def plural(name):
    if name.endswith("s"): return name
    if name.endswith(("sh", "ch", "x")): return name + "es"
    if name.endswith("y") and name[-2] not in "aeiou": return name[:-1] + "ies"
    return name + "s"


def load_coco(ann_dir):
    inst = json.load(open(os.path.join(ann_dir, "instances_val2017.json")))
    cats = {c["id"]: c["name"] for c in inst["categories"]}
    imgs = {im["id"]: im for im in inst["images"]}
    per_img = collections.defaultdict(list)
    for a in inst["annotations"]:
        if not a.get("iscrowd", 0):
            per_img[a["image_id"]].append(a)
    return cats, imgs, per_img


def cooccurrence(per_img):
    co, freq = collections.defaultdict(collections.Counter), collections.Counter()
    for anns in per_img.values():
        present = {a["category_id"] for a in anns}
        for c in present:
            freq[c] += 1
            for d in present:
                if c != d:
                    co[c][d] += 1
    return co, freq


def obj_pair(present, co, freq, all_ids, rng, want_true_rarer):
    """Return (true_cat_id, false_cat_id) matched on log-frequency.

    want_true_rarer alternates across the dataset so that 'the rarer word' is
    the true one exactly half the time -> frequency is label-uninformative.
    """
    cand_d = collections.Counter()
    for c in present:
        for d, n in co[c].items():
            if d not in present:
                cand_d[d] += n
    pool_d = [d for d, _ in cand_d.most_common(25)] or \
             [d for d in all_ids if d not in present]
    if not pool_d:
        return None
    best = None
    for c in present:
        for d in pool_d:
            gap = abs(math.log1p(freq[c]) - math.log1p(freq[d]))
            rarer_ok = (freq[c] < freq[d]) == want_true_rarer
            if freq[c] == freq[d]:
                rarer_ok = True
            # matched frequency first, correct side second
            score = gap + (0.0 if rarer_ok else 5.0)
            if best is None or score < best[0]:
                best = (score, c, d)
    if best is None or best[0] >= 5.0:
        return None                     # could not satisfy the balance -> skip
    return best[1], best[2]


def spatial_candidates(img, anns, cats):
    by_cat = collections.defaultdict(list)
    for a in anns:
        by_cat[a["category_id"]].append(a)
    singles = {c: v[0] for c, v in by_cat.items() if len(v) == 1}
    W, area_img = img["width"], img["width"] * img["height"]
    ids, out = sorted(singles), []
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            A, B = singles[ids[i]], singles[ids[j]]
            ax, aw = A["bbox"][0], A["bbox"][2]
            bx, bw = B["bbox"][0], B["bbox"][2]
            acx, bcx = ax + aw / 2, bx + bw / 2
            if abs(acx - bcx) < 0.20 * W:                       continue
            if max(0, min(ax+aw, bx+bw) - max(ax, bx)) > 0.25 * min(aw, bw): continue
            if min(A["area"], B["area"]) < 0.01 * area_img:     continue
            out.append((cats[ids[i]], cats[ids[j]],
                        "left" if acx < bcx else "right",
                        [A["bbox"], B["bbox"]]))
    return out


def quantity_candidates(img, anns, cats):
    by_cat, area_img = collections.defaultdict(list), img["width"] * img["height"]
    for a in anns:
        if a["area"] >= 0.005 * area_img:
            by_cat[a["category_id"]].append(a)
    return [(cats[c], len(v), [a["bbox"] for a in v])
            for c, v in by_cat.items() if len(v) in QTY_SUPPORT]


def balanced_false_counts(true_counts, rng):
    """Assign false counts so that their multiset EQUALS the multiset of true
    counts and false != true everywhere.

    Sorting the counts and taking a cyclic shift of n//2 gives such an
    assignment whenever no single count value holds more than half the items;
    the caller must downsample to make that hold (balanced_subset below).
    """
    n = len(true_counts)
    if n == 0:
        return []
    order = sorted(range(n), key=lambda i: true_counts[i])
    srt = [true_counts[i] for i in order]
    shift = n // 2
    out = [None] * n
    for k, i in enumerate(order):
        out[i] = srt[(k + shift) % n]
    if any(out[i] == true_counts[i] for i in range(n)):
        return None
    return out


def balanced_subset(idx_counts, rng):
    """Drop items until no count value exceeds half the remaining items, which
    is exactly the condition under which a balanced assignment exists."""
    keep = list(range(len(idx_counts)))
    while True:
        hist = collections.Counter(idx_counts[i] for i in keep)
        top, m = hist.most_common(1)[0]
        if m * 2 <= len(keep):
            return keep
        excess = m - len(keep) // 2
        tops = [i for i in keep if idx_counts[i] == top]
        rng.shuffle(tops)
        drop = set(tops[:excess])
        keep = [i for i in keep if i not in drop]
        if len(keep) < 10:
            return keep


def build(ann_dir, img_root, out_path, n_each):
    rng = random.Random(0)
    cats, imgs, per_img = load_coco(ann_dir)
    co, freq = cooccurrence(per_img)
    all_ids = list(cats)

    img_ids = sorted(per_img); rng.shuffle(img_ids)
    items, pid = [], 0
    n_obj = n_spa = 0
    qty_raw = []

    for iid in img_ids:
        anns, img = per_img[iid], imgs[iid]
        if not anns: continue
        fn = os.path.join(img_root, img["file_name"])
        present = {a["category_id"] for a in anns}

        if n_obj < n_each:
            pair = obj_pair(present, co, freq, all_ids, rng,
                            want_true_rarer=(n_obj % 2 == 0))
            if pair:
                c, d = pair; pid += 1; n_obj += 1
                items.append(dict(
                    pair_id=f"os{pid}", image_id=iid, image=fn, type="object_swap",
                    claim_true=TPL_OBJ.format(obj=cats[c]),
                    claim_false=TPL_OBJ.format(obj=cats[d]),
                    slot_true=cats[c], slot_false=cats[d],
                    evidence=[a["bbox"] for a in anns if a["category_id"] == c],
                    freq_true=freq[c], freq_false=freq[d]))

        if n_spa < n_each:
            sp = spatial_candidates(img, anns, cats)
            if sp:
                a, b, rel, ev = sp[0]
                flip = "right" if rel == "left" else "left"
                pid += 1; n_spa += 1
                items.append(dict(
                    pair_id=f"sp{pid}", image_id=iid, image=fn, type="spatial_relation",
                    claim_true=TPL_SPA.format(a=a, rel=rel, b=b),
                    claim_false=TPL_SPA.format(a=a, rel=flip, b=b),
                    slot_true=rel, slot_false=flip, evidence=ev,
                    freq_true=None, freq_false=None))

        if len(qty_raw) < n_each:
            q = quantity_candidates(img, anns, cats)
            if q:
                obj, n, ev = q[0]
                qty_raw.append((iid, fn, obj, n, ev))

        if n_obj >= n_each and n_spa >= n_each and len(qty_raw) >= n_each:
            break

    raw_counts = [r[3] for r in qty_raw]
    keep = balanced_subset(raw_counts, rng)
    dropped = len(qty_raw) - len(keep)
    qty_raw = [qty_raw[i] for i in keep]
    false_counts = balanced_false_counts([r[3] for r in qty_raw], rng)
    if false_counts is None:
        raise SystemExit("could not balance quantity counts even after subsetting")
    print(f"quantity: dropped {dropped} items so that no count exceeds half "
          f"the arm; {len(qty_raw)} kept")
    for (iid, fn, obj, n, ev), nf in zip(qty_raw, false_counts):
        pid += 1
        items.append(dict(
            pair_id=f"qt{pid}", image_id=iid, image=fn, type="quantity",
            claim_true=TPL_QTY.format(n=n, obj_plural=plural(obj)),
            claim_false=TPL_QTY.format(n=nf, obj_plural=plural(obj)),
            slot_true=n, slot_false=nf, evidence=ev,
            freq_true=None, freq_false=None))

    rng.shuffle(items)
    for it in items:
        o = rng.choice(items)
        if o["image_id"] != it["image_id"]:
            it["foil_image"], it["foil_image_id"] = o["image"], o["image_id"]

    with open(out_path, "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")

    print("wrote", out_path, len(items), "pairs",
          dict(collections.Counter(i["type"] for i in items)))

    # ---- design audits that need no model at all ----
    os_items = [i for i in items if i["type"] == "object_swap"]
    rarer = sum(i["freq_true"] < i["freq_false"] for i in os_items)
    gaps = [abs(math.log1p(i["freq_true"]) - math.log1p(i["freq_false"])) for i in os_items]
    print(f"object_swap: true-word-is-rarer in {rarer}/{len(os_items)} "
          f"({rarer/max(1,len(os_items)):.3f}, target 0.500); "
          f"mean |log-freq gap| {sum(gaps)/max(1,len(gaps)):.3f}")
    qt = [i for i in items if i["type"] == "quantity"]
    ht = collections.Counter(i["slot_true"] for i in qt)
    hf = collections.Counter(i["slot_false"] for i in qt)
    print(f"quantity: hist(true)={dict(sorted(ht.items()))}")
    print(f"quantity: hist(false)={dict(sorted(hf.items()))}  (must be identical)")
    print(f"quantity: mean |true-false| = "
          f"{sum(abs(i['slot_true']-i['slot_false']) for i in qt)/max(1,len(qt)):.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann_dir", default="/workspace/rehan1/cfmc/data/coco/annotations")
    ap.add_argument("--img_root", default="/workspace/rehan1/cfmc/data/coco/val2017")
    ap.add_argument("--out", default="/workspace/rehan1/cfmc/data/cfmc_pilot_v1.jsonl")
    ap.add_argument("--n_each", type=int, default=1200)
    a = ap.parse_args()
    build(a.ann_dir, a.img_root, a.out, a.n_each)
