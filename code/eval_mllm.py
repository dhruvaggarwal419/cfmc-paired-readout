"""
CFMC pilot evaluator.

Scores every claim with a constrained Yes/No readout (first-token logits for
" Yes" vs " No"), which gives both a decision and a usable confidence, so
calibration is measurable without a second pass.

Modes
  full  : image + claim                      (the real task)
  blind : claim only, no image               (language-prior control)
  foil  : unrelated image + the TRUE claim   (yes-bias control; label = False)

Pair-level metric (CCS): the model must accept claim_true AND reject
claim_false for the same image. Item-level accuracy hides exactly the failure
the paper is about, so it is reported but never used as the headline.
"""
import os, json, argparse, time, collections
os.environ.setdefault("HF_HOME", "/workspace/rehan1/hf_cache")

import torch
from PIL import Image

PROMPT = ("Answer with exactly one word, Yes or No.\n"
          "Claim: {claim}\n"
          "Is the claim true of the image?")
PROMPT_BLIND = ("Answer with exactly one word, Yes or No.\n"
                "Claim: {claim}\n"
                "Is the claim true?")


class QwenVL:
    def __init__(self, path, dtype=torch.bfloat16):
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        self.proc = AutoProcessor.from_pretrained(path)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            path, torch_dtype=dtype, device_map="cuda:0", attn_implementation="sdpa")
        self.model.eval()
        tok = self.proc.tokenizer
        self.yes = [tok.encode(t, add_special_tokens=False)[0] for t in ("Yes", " Yes", "yes")]
        self.no = [tok.encode(t, add_special_tokens=False)[0] for t in ("No", " No", "no")]

    def build(self, claim, image_path):
        if image_path is None:
            msg = [{"role": "user", "content": [{"type": "text",
                   "text": PROMPT_BLIND.format(claim=claim)}]}]
            text = self.proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
            return self.proc(text=[text], return_tensors="pt", padding=True)
        img = Image.open(image_path).convert("RGB")
        msg = [{"role": "user", "content": [{"type": "image"},
               {"type": "text", "text": PROMPT.format(claim=claim)}]}]
        text = self.proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        # padding=True is needed by the any-resolution processors (SmolVLM2,
        # LLaVA-OneVision): they emit variable-length patch grids that will not
        # stack into a tensor otherwise, even for a single image.
        return self.proc(text=[text], images=[img], return_tensors="pt", padding=True)

    @torch.no_grad()
    def p_yes(self, claim, image_path):
        inp = self.build(claim, image_path).to("cuda:0")
        logits = self.model(**inp).logits[0, -1].float()
        lp = torch.log_softmax(logits, -1)
        y = torch.logsumexp(lp[self.yes], 0)
        n = torch.logsumexp(lp[self.no], 0)
        return float(torch.softmax(torch.stack([y, n]), 0)[0])


class LlavaOV(QwenVL):
    def __init__(self, path, dtype=torch.bfloat16):
        from transformers import AutoProcessor, LlavaOnevisionForConditionalGeneration
        self.proc = AutoProcessor.from_pretrained(path)
        self.model = LlavaOnevisionForConditionalGeneration.from_pretrained(
            path, torch_dtype=dtype, device_map="cuda:0")
        self.model.eval()
        tok = self.proc.tokenizer
        self.yes = [tok.encode(t, add_special_tokens=False)[0] for t in ("Yes", " Yes", "yes")]
        self.no = [tok.encode(t, add_special_tokens=False)[0] for t in ("No", " No", "no")]


class AutoVLM(QwenVL):
    """Any image-text model transformers can load through its Auto class.

    Used for the families that are not Qwen2.5-VL (SmolVLM2 here).  Only the
    loader differs; the prompt, the constrained Yes/No readout and the scoring
    are inherited unchanged, so a cross-model comparison is not confounded by
    the way each model is queried.
    """
    def __init__(self, path, dtype=torch.bfloat16):
        from transformers import AutoProcessor, AutoModelForImageTextToText
        self.proc = AutoProcessor.from_pretrained(path)
        self.model = AutoModelForImageTextToText.from_pretrained(
            path, dtype=dtype, device_map="cuda:0")
        self.model.eval()
        tok = self.proc.tokenizer
        self.yes = [tok.encode(t, add_special_tokens=False)[0] for t in ("Yes", " Yes", "yes")]
        self.no = [tok.encode(t, add_special_tokens=False)[0] for t in ("No", " No", "no")]


def ece(probs, labels, bins=10):
    e, n = 0.0, len(probs)
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, p in enumerate(probs) if (p > lo or b == 0) and p <= hi]
        if not idx:
            continue
        conf = sum(probs[i] for i in idx) / len(idx)
        acc = sum(labels[i] for i in idx) / len(idx)
        e += len(idx) / n * abs(conf - acc)
    return e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="/workspace/rehan1/cfmc/data/cfmc_pilot_v0.jsonl")
    ap.add_argument("--model", required=True)
    ap.add_argument("--arch", default="qwenvl", choices=["qwenvl", "llavaov", "auto"])
    ap.add_argument("--mode", default="full", choices=["full", "blind", "foil"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    items = [json.loads(l) for l in open(a.bench)]
    if a.limit:
        items = items[:a.limit]

    M = {"qwenvl": QwenVL, "llavaov": LlavaOV, "auto": AutoVLM}[a.arch](a.model)
    free, tot = torch.cuda.mem_get_info()
    print(f"loaded; free {free/1e9:.1f}/{tot/1e9:.1f} GB", flush=True)

    recs, t0 = [], time.time()
    for k, it in enumerate(items):
        if a.mode == "foil":
            if "foil_image" not in it:
                continue
            p = M.p_yes(it["claim_true"], it["foil_image"])
            recs.append(dict(pair_id=it["pair_id"], type=it["type"],
                             which="foil", label=0, p_yes=p))
        else:
            img_t = None if a.mode == "blind" else it["image"]
            pt = M.p_yes(it["claim_true"], img_t)
            pf = M.p_yes(it["claim_false"], img_t)
            recs.append(dict(pair_id=it["pair_id"], type=it["type"],
                             which="true", label=1, p_yes=pt))
            recs.append(dict(pair_id=it["pair_id"], type=it["type"],
                             which="false", label=0, p_yes=pf))
        if (k + 1) % 100 == 0:
            print(f"{k+1}/{len(items)}  {(time.time()-t0)/(k+1):.2f}s/item", flush=True)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")

    # summary
    by_pair = collections.defaultdict(dict)
    for r in recs:
        by_pair[r["pair_id"]][r["which"]] = r
    acc = sum((r["p_yes"] > .5) == bool(r["label"]) for r in recs) / len(recs)
    print(f"\nitem accuracy {acc:.4f}  n={len(recs)}")
    if a.mode != "foil":
        ccs = [1.0 if (v["true"]["p_yes"] > .5 and v["false"]["p_yes"] <= .5) else 0.0
               for v in by_pair.values() if "true" in v and "false" in v]
        print(f"pair CCS       {sum(ccs)/len(ccs):.4f}  n={len(ccs)}")
        for t in sorted({r['type'] for r in recs}):
            sub = [1.0 if (v["true"]["p_yes"] > .5 and v["false"]["p_yes"] <= .5) else 0.0
                   for v in by_pair.values()
                   if "true" in v and v["true"]["type"] == t and "false" in v]
            print(f"  CCS[{t:17s}] {sum(sub)/len(sub):.4f}  n={len(sub)}")
    yes_rate = sum(r["p_yes"] > .5 for r in recs) / len(recs)
    conf = [r["p_yes"] if r["label"] else 1 - r["p_yes"] for r in recs]
    print(f"yes-rate {yes_rate:.4f}   ECE {ece([max(r['p_yes'],1-r['p_yes']) for r in recs], [int((r['p_yes']>.5)==bool(r['label'])) for r in recs]):.4f}")
    print("DONE")


if __name__ == "__main__":
    main()
