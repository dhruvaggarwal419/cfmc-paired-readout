"""
CFMC pilot benchmark builder (Arm T: claim-side counterfactuals, image fixed).

Produces paired items: for one image and one fact, an ENTAILED claim and a
CONTRADICTED (counterfactual) claim that differ in exactly one semantic slot.

Perturbation types: object_swap, spatial_relation, quantity.
(attribute arm is added separately once Visual Genome attributes.json is on disk)

Shortcut controls are part of the schema, not an afterthought:
  - every item carries the surface features needed for a lexical-bias audit
  - blind (no-image) evaluation runs on exactly the same claims
  - 'random_image' foils reuse the same claim text on an unrelated image
"""
import json, os, random, argparse, collections, math

random.seed(0)

TEMPLATES = {
    "object_swap":      "There is a {obj} in this image.",
    "spatial_relation": "The {a} is to the {rel} of the {b}.",
    "quantity":         "There are exactly {n} {obj_plural} in this image.",
}


def plural(name):
    if name.endswith("s"):
        return name
    if name.endswith(("sh", "ch", "x")):
        return name + "es"
    if name.endswith("y") and name[-2] not in "aeiou":
        return name[:-1] + "ies"
    return name + "s"


def load_coco(ann_dir):
    inst = json.load(open(os.path.join(ann_dir, "instances_val2017.json")))
    cats = {c["id"]: c["name"] for c in inst["categories"]}
    imgs = {im["id"]: im for im in inst["images"]}
    per_img = collections.defaultdict(list)
    for a in inst["annotations"]:
        if a.get("iscrowd", 0):
            continue
        per_img[a["image_id"]].append(a)
    return cats, imgs, per_img


def cooccurrence(cats, per_img):
    """Category co-occurrence, used so that a swapped-in object is plausible
    rather than obviously out of context (an out-of-context word is a shortcut)."""
    co = collections.defaultdict(collections.Counter)
    freq = collections.Counter()
    for anns in per_img.values():
        present = {a["category_id"] for a in anns}
        for c in present:
            freq[c] += 1
            for d in present:
                if c != d:
                    co[c][d] += 1
    return co, freq


def pick_distractor(present_ids, co, freq, all_ids, rng):
    """Absent category that co-occurs often with what IS present, and whose
    corpus frequency is in the same band as the present categories -> the
    true and false claims are matched on word frequency."""
    scores = collections.Counter()
    for c in present_ids:
        for d, n in co[c].items():
            if d not in present_ids:
                scores[d] += n
    if not scores:
        cand = [c for c in all_ids if c not in present_ids]
        return rng.choice(cand) if cand else None
    top = [d for d, _ in scores.most_common(12)]
    present_freq = sum(freq[c] for c in present_ids) / max(1, len(present_ids))
    top.sort(key=lambda d: abs(math.log1p(freq[d]) - math.log1p(present_freq)))
    return top[0] if top else None


def spatial_items(img, anns, cats, rng):
    """Only unambiguous left/right pairs: one instance of each category,
    clear horizontal separation, little horizontal overlap."""
    by_cat = collections.defaultdict(list)
    for a in anns:
        by_cat[a["category_id"]].append(a)
    singles = {c: v[0] for c, v in by_cat.items() if len(v) == 1}
    W = img["width"]
    out = []
    ids = list(singles)
    rng.shuffle(ids)
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            A, B = singles[ids[i]], singles[ids[j]]
            ax, aw = A["bbox"][0], A["bbox"][2]
            bx, bw = B["bbox"][0], B["bbox"][2]
            acx, bcx = ax + aw / 2, bx + bw / 2
            if abs(acx - bcx) < 0.20 * W:
                continue
            overlap = max(0, min(ax + aw, bx + bw) - max(ax, bx))
            if overlap > 0.25 * min(aw, bw):
                continue
            if min(A["area"], B["area"]) < 0.01 * img["width"] * img["height"]:
                continue
            rel = "left" if acx < bcx else "right"
            out.append((cats[ids[i]], cats[ids[j]], rel,
                        [A["bbox"], B["bbox"]]))
    return out


def quantity_items(img, anns, cats, rng):
    by_cat = collections.defaultdict(list)
    area_img = img["width"] * img["height"]
    for a in anns:
        if a["area"] >= 0.005 * area_img:       # drop specks nobody can count
            by_cat[a["category_id"]].append(a)
    out = []
    for c, v in by_cat.items():
        n = len(v)
        if 2 <= n <= 6:
            out.append((cats[c], n, [a["bbox"] for a in v]))
    return out


def build(ann_dir, out_path, n_target, img_root):
    rng = random.Random(0)
    cats, imgs, per_img = load_coco(ann_dir)
    co, freq = cooccurrence(cats, per_img)
    all_ids = list(cats)

    items, pid = [], 0
    img_ids = sorted(per_img)
    rng.shuffle(img_ids)
    quota = {k: n_target // 3 for k in TEMPLATES}

    for iid in img_ids:
        if all(q <= 0 for q in quota.values()):
            break
        anns = per_img[iid]
        if not anns:
            continue
        img = imgs[iid]
        fn = os.path.join(img_root, img["file_name"])
        present = {a["category_id"] for a in anns}

        if quota["object_swap"] > 0:
            d = pick_distractor(present, co, freq, all_ids, rng)
            if d is not None:
                true_cat = cats[rng.choice(sorted(present))]
                pid += 1
                items.append(dict(
                    pair_id=f"os{pid}", image_id=iid, image=fn, type="object_swap",
                    claim_true=TEMPLATES["object_swap"].format(obj=true_cat),
                    claim_false=TEMPLATES["object_swap"].format(obj=cats[d]),
                    slot_true=true_cat, slot_false=cats[d],
                    evidence=[a["bbox"] for a in anns
                              if cats[a["category_id"]] == true_cat],
                    freq_true=freq[rng.choice(sorted(present))], freq_false=freq[d]))
                quota["object_swap"] -= 1

        if quota["spatial_relation"] > 0:
            sp = spatial_items(img, anns, cats, rng)
            if sp:
                a, b, rel, ev = sp[0]
                flip = "right" if rel == "left" else "left"
                pid += 1
                items.append(dict(
                    pair_id=f"sp{pid}", image_id=iid, image=fn, type="spatial_relation",
                    claim_true=TEMPLATES["spatial_relation"].format(a=a, rel=rel, b=b),
                    claim_false=TEMPLATES["spatial_relation"].format(a=a, rel=flip, b=b),
                    slot_true=rel, slot_false=flip, evidence=ev,
                    freq_true=None, freq_false=None))
                quota["spatial_relation"] -= 1

        if quota["quantity"] > 0:
            qs = quantity_items(img, anns, cats, rng)
            if qs:
                obj, n, ev = qs[0]
                choices = [x for x in range(1, 9) if x != n]
                # near-miss counts only: n+-1 or n+-2, so the false claim is not
                # rejectable from the number alone
                near = [x for x in choices if abs(x - n) <= 2] or choices
                nf = rng.choice(near)
                pid += 1
                items.append(dict(
                    pair_id=f"qt{pid}", image_id=iid, image=fn, type="quantity",
                    claim_true=TEMPLATES["quantity"].format(n=n, obj_plural=plural(obj)),
                    claim_false=TEMPLATES["quantity"].format(n=nf, obj_plural=plural(obj)),
                    slot_true=n, slot_false=nf, evidence=ev,
                    freq_true=None, freq_false=None))
                quota["quantity"] -= 1

    # random-image foils: same TRUE claim, unrelated image -> should flip to False
    pool = [it for it in items]
    for it in pool:
        other = rng.choice(pool)
        if other["image_id"] != it["image_id"]:
            it["foil_image"] = other["image"]
            it["foil_image_id"] = other["image_id"]

    with open(out_path, "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")

    counts = collections.Counter(it["type"] for it in items)
    print("wrote", out_path, len(items), "pairs", dict(counts))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann_dir", default="/workspace/rehan1/cfmc/data/coco/annotations")
    ap.add_argument("--img_root", default="/workspace/rehan1/cfmc/data/coco/val2017")
    ap.add_argument("--out", default="/workspace/rehan1/cfmc/data/cfmc_pilot_v0.jsonl")
    ap.add_argument("--n", type=int, default=4500)
    a = ap.parse_args()
    build(a.ann_dir, a.out, a.n, a.img_root)
