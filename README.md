# The Claim Is Not the Unit

Code and data for *The Claim Is Not the Unit: Item-Level Bias in Single-Claim
Evaluation of Vision–Language Models*.

The paper's claim is about a **scoring rule**, not about a model. A hallucination
benchmark that shows one claim at a time and thresholds the answer charges each
model for a per-image offset that carries no information about which claim is
true. The offset cannot be removed by any monotone recalibration, and it falls
harder on weaker readers, so gaps between models come out stretched.

Everything in the paper is computed by one script from the raw per-claim logits
in `logits/`. **No GPU is needed to reproduce any table.**

```
python3 code/analyze_all.py
```

That prints every table in the paper. It takes a few minutes, almost all of it
in the bootstrap.

## Layout

```
bench/items.jsonl             2922 items: image, two claims, ground truth, foil image
bench/items_v0_leaky.jsonl    the FIRST version, which failed its own audit — kept on purpose
logits/<model>_<cond>.jsonl   raw per-claim scores, 4 models x 3 conditions
code/build_pilot_v1.py        the released benchmark builder (seeded)
code/build_pilot.py           the first builder, for comparison
code/eval_mllm.py             runs a model over the benchmark (needs a GPU)
code/analyze_all.py           every number in the paper
```

The four models are Qwen2.5-VL-7B-Instruct, Qwen2.5-VL-3B-Instruct,
LLaVA-OneVision-7B and SmolVLM2-2.2B-Instruct, all public and all used frozen.
Weights are not redistributed here.

## Data format

`bench/items.jsonl` — one record per item:

```json
{"pair_id": "os444", "image_id": 134112,
 "image": ".../val2017/000000134112.jpg", "type": "object_swap",
 "claim_true":  "There is a bed in this image.",
 "claim_false": "There is a bicycle in this image.",
 "slot_true": "bed", "slot_false": "bicycle",
 "evidence": [[2.4, 6.47, 496.76, 341.02]],
 "freq_true": 149, "freq_false": 149,
 "foil_image": ".../val2017/000000025394.jpg", "foil_image_id": 25394}
```

`logits/*.jsonl` — one record per *claim*, so two per item in `full` and
`blind`, one per item in `foil`:

```json
{"pair_id": "os444", "type": "object_swap", "which": "true",
 "label": 1, "p_yes": 0.9999}
```

`p_yes` is the probability of the Yes token against the No token at the first
decoded position. The analysis takes its log-odds; nothing else is used.

The three conditions are `full` (image + claim), `blind` (claim only — the
language-prior control) and `foil` (the *true* claim with an unrelated image,
for which the correct answer is No).

## Three things to know before you build on this

These are in the paper too, but they belong next to the files.

1. **The count family's labels are not what a person would count.** The builder
   counts an instance only if its COCO segment covers at least 0.5% of the
   image. On a crowded photograph "exactly 4 persons" can be the annotated
   truth while twenty people are visible. 10.2% of count items sit on an image
   carrying a COCO `iscrowd` region. The paper reports what happens if you drop
   this family entirely: the main result gets *stronger*, not weaker.

2. **"Not annotated" is not "not present."** The object family draws its false
   object from categories COCO did not annotate on that image. COCO's
   annotation is not a complete inventory, so a false claim can occasionally
   name something that is actually visible. We found one by hand and did not
   measure the rate.

3. **The blind control passes pooled and not per family.** Object substitution
   is below chance for all four models, meaning a text-only residue points at
   the *false* claim. That direction makes the task harder, so it cannot
   manufacture the result — but it is there, and `code/analyze_all.py` prints
   it.

None of these affects the comparison the paper makes, because a wrong label is
wrong for *both* scoring rules at once and so cannot open a gap between them.
They do affect what the absolute accuracies mean.

## Re-running the leak audit

If you modify the benchmark, re-run the blind condition and check the per-family
numbers, not the pooled one. Pooling is what hid the leak in our first version:
`bench/items_v0_leaky.jsonl` scores 0.276 blind on object substitution and
0.655 on counts, and we have kept it in the release so the audit can be
demonstrated on a set that genuinely fails.

## Data provenance

Images and instance annotations are COCO `val2017`, used under its own terms.
No COCO image is redistributed here; `bench/items.jsonl` carries image ids and
paths so the originals can be fetched from the COCO site.
