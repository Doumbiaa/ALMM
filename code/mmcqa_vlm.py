"""MMCultureQA Task 2 (Swahili): QLoRA fine-tuning of a Qwen3.5 VLM + candidate generation.

One process = one model on one GPU. The notebook launches two of these in parallel (GPU0 / GPU1).
Outputs in <work>/<tag>/:
  cands_dev.json, cands_devtest.json   {id: [greedy, sample1, ...]}
  zeroshot_dev.json                    {id: greedy answer before fine-tuning}   (optional)
  adapter/                             LoRA weights
  log.txt
"""
import argparse, json, math, os, random, re, sys, time, zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

p = argparse.ArgumentParser()
p.add_argument("--model", default="Qwen/Qwen3.5-9B")
p.add_argument("--tag", default="qwen35_9b")
p.add_argument("--work", default="/kaggle/working/mmcqa_sw")
p.add_argument("--neighbors", default=None, help="json {split: [[train idx]...]} from the notebook")
p.add_argument("--train-splits", default="train", help="'train' or 'train,dev' (final model)")
p.add_argument("--eval-splits", default="dev,devtest")
p.add_argument("--epochs", type=float, default=1.0)
p.add_argument("--hours", type=float, default=6.0, help="training time cap")
p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--rank", type=int, default=16)
p.add_argument("--micro", type=int, default=2)
p.add_argument("--accum", type=int, default=8)
p.add_argument("--k-shots", type=int, default=4)
p.add_argument("--train-pix", type=int, default=512 * 512)
p.add_argument("--infer-pix", type=int, default=640 * 640)
p.add_argument("--infer-batch", type=int, default=8)
p.add_argument("--n-samples", type=int, default=4, help="sampled candidates per item for MBR")
p.add_argument("--zero-shot", action="store_true", help="score the base model on dev before training")
p.add_argument("--no-quant", action="store_true")
p.add_argument("--device", default="cuda")
p.add_argument("--limit", type=int, default=0, help="smoke test: use only N rows per split")
p.add_argument("--max-steps", type=int, default=0)
p.add_argument("--ckpt-every", type=int, default=40, help="save LoRA + optimizer every N steps (resume after a cut)")
p.add_argument("--fit-hours", action="store_true", help="shrink the number of steps so that the full LR schedule fits in --hours")
p.add_argument("--seed", type=int, default=27)
p.add_argument("--train-jsonl", default=None, help="train rows written by the notebook (all data); rows may carry '_zip' = 'archive@revision'")
p.add_argument("--devtest-jsonl", default=None, help="devtest rows written by the notebook (e.g. the 995 leaderboard ids)")
p.add_argument("--dev-jsonl", default=None, help="dev rows written by the notebook (e.g. ASR transcripts for Task 1)")
p.add_argument("--no-train", action="store_true", help="few-shot inference with the base model only (no LoRA)")
p.add_argument("--multi-gpu", action="store_true", help="spread the model over all visible GPUs (device_map=auto)")
p.add_argument("--smoke", action="store_true", help="local test: dev data stands in for train")
args = p.parse_args()

OUT = Path(args.work) / args.tag
OUT.mkdir(parents=True, exist_ok=True)
LOG = open(OUT / "log.txt", "a", encoding="utf-8")


def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + "\n"); LOG.flush()


random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
DEV = torch.device(args.device)
CUDA = DEV.type == "cuda"

# ---------------------------------------------------------------- data
from huggingface_hub import hf_hub_download

REPO = "QCRI/MMCQA-SemEval27"


def get(name):
    return hf_hub_download(REPO, name, repo_type="dataset")


SPLITS = sorted(set(args.train_splits.split(",") + args.eval_splits.split(",") + ["train"]))
data, zips = {}, {}
for s in SPLITS:
    src = "dev" if (args.smoke and s == "train") else s
    data[s] = [json.loads(l) for l in open(get(f"qa/tanzania/{src}_sw.jsonl"), encoding="utf-8-sig") if l.strip()]
    if args.limit:
        data[s] = data[s][:args.limit]
    zips[s] = zipfile.ZipFile(get(f"archives/images_tanzania_sw_{src}.zip"))
    log(s, len(data[s]))
if args.train_jsonl:                          # same train rows, same order as the notebook (neighbour indices)
    data["train"] = [json.loads(l) for l in open(args.train_jsonl, encoding="utf-8") if l.strip()]
    if args.limit:
        data["train"] = data["train"][:args.limit]
    log("train (notebook file)", len(data["train"]))
if args.dev_jsonl and "dev" in data:
    data["dev"] = [json.loads(l) for l in open(args.dev_jsonl, encoding="utf-8") if l.strip()]
    if args.limit:
        data["dev"] = data["dev"][:args.limit]
    log("dev (notebook file)", len(data["dev"]))
if args.devtest_jsonl and "devtest" in data:
    data["devtest"] = [json.loads(l) for l in open(args.devtest_jsonl, encoding="utf-8") if l.strip()]
    if args.limit:
        data["devtest"] = data["devtest"][:args.limit]
    log("devtest (notebook file)", len(data["devtest"]))
ZIPS = {}
def zip_for(key):
    if key not in ZIPS:
        name, rev = key.split("@")
        ZIPS[key] = zipfile.ZipFile(hf_hub_download(REPO, name, repo_type="dataset", revision=rev or None))
    return ZIPS[key]


def load_image(split, row, max_pix):
    with (zip_for(row["_zip"]) if "_zip" in row else zips[split]).open(row["image"]) as f:
        im = ImageOps.exif_transpose(Image.open(f)).convert("RGB")
    w, h = im.size
    if w * h > max_pix:                      # cap the number of visual tokens (32 px per token for Qwen3.5)
        r = math.sqrt(max_pix / (w * h))
        im = im.resize((max(32, int(w * r)), max(32, int(h * r))), Image.Resampling.BICUBIC)
    return im


# retrieved neighbours (indices into train) -> few-shot answers in the prompt (style, vocabulary, casing)
if args.neighbors and Path(args.neighbors).exists():
    NB = json.load(open(args.neighbors))
else:
    NB = {s: [[] for _ in data[s]] for s in SPLITS}
    log("WARNING: no neighbours file, running without few-shot examples")
train_rows = data["train"]

INSTR = ("Answer the question about the image in Swahili. Give only the short answer "
         "(usually 1-3 words, a number as digits), in the same style as the examples.")


def user_text(split, i, training=False):
    row = data[split][i]
    nb = [j for j in (NB[split][i] if i < len(NB.get(split, [])) else [])[:12] if j < len(train_rows) and not (split == "train" and j == i)]
    if training and len(nb) > args.k_shots:            # augmentation: random subset of the 12 closest
        nb = random.sample(nb, args.k_shots)
    nb = nb[:args.k_shots]
    ex = "\n".join(f"Swali: {train_rows[j]['question']}\nJibu: {train_rows[j]['answer']}" for j in nb)
    head = f"{INSTR}\n\nExamples from similar images:\n{ex}\n\n" if ex else f"{INSTR}\n\n"
    return f"{head}Swali: {row['question']}\nJibu:"


# ---------------------------------------------------------------- model
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

proc = AutoProcessor.from_pretrained(args.model)
tok = proc.tokenizer
BF16 = CUDA and torch.cuda.get_device_capability(DEV.index or 0)[0] >= 8      # A100/L4: bf16 (no fp16 overflow)
COMPUTE = (torch.bfloat16 if BF16 else torch.float16) if CUDA else torch.float32     # T4: no bf16


def load_model(compute):
    kw = dict(dtype=compute, low_cpu_mem_usage=True)
    if not args.no_quant and CUDA:
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute,
            llm_int8_skip_modules=["visual", "vision", "merger", "lm_head"])
        kw["device_map"] = {"": DEV.index or 0}
        if args.multi_gpu and torch.cuda.device_count() > 1:
            n = torch.cuda.device_count()
            kw["device_map"] = "auto"      # GPU 0 also holds the inputs/activations -> give it less weight memory
            g0 = "11GiB" if args.no_train else "9GiB"   # training: keep room on GPU 0 for activations
            kw["max_memory"] = {i: (g0 if i == 0 else "14GiB") for i in range(n)} | {"cpu": "24GiB"}
    m = AutoModelForImageTextToText.from_pretrained(args.model, **kw)
    if not kw.get("device_map"):
        m = m.to(DEV)
    m.config.use_cache = False
    return m


model = load_model(COMPUTE)
log("loaded", args.model, "params(B)=", round(sum(p.numel() for p in model.parameters()) / 1e9, 2))


def chat(text):
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
    try:
        return proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


END = "<|im_end|>"


def batch_inputs(split, idx, training, max_pix, aug=False):
    prompts = [chat(user_text(split, i, training)) for i in idx]
    images = []
    for i in idx:
        mp = max_pix
        if aug:                                   # resolution jitter (no flips/crops: left/right & counting questions)
            mp = int(max_pix * random.uniform(0.6, 1.0))
        im = load_image(split, data[split][i], mp)
        if aug and random.random() < 0.5:
            from torchvision.transforms import ColorJitter
            im = ColorJitter(0.15, 0.15, 0.1)(im)
        images.append([im])
    if training:
        answers = [str(data[split][i]["answer"]).strip() for i in idx]
        texts = [pr + a + END for pr, a in zip(prompts, answers)]
        n_tgt = [len(tok(t, add_special_tokens=False).input_ids) - len(tok(pr, add_special_tokens=False).input_ids)
                 for t, pr in zip(texts, prompts)]
        tok.padding_side = "left"                 # every row ends at the same position -> answers are the last tokens
        enc = proc(text=texts, images=images, padding=True, return_tensors="pt")
        labels = torch.full_like(enc["input_ids"], -100)
        for r in range(len(idx)):
            labels[r, -n_tgt[r]:] = enc["input_ids"][r, -n_tgt[r]:]
        enc["labels"] = labels
    else:
        tok.padding_side = "left"
        enc = proc(text=prompts, images=images, padding=True, return_tensors="pt")
    enc = enc.to(DEV)
    if "pixel_values" in enc:
        enc["pixel_values"] = enc["pixel_values"].to(COMPUTE)
    return enc


def lm_loss(enc):
    """Cross-entropy on the answer tokens only. Logits are computed for the last k positions instead of the
    whole sequence (vocab = 248k: full logits cost several GB and caused an OOM with the 9B)."""
    labels = enc.pop("labels")
    k = int((labels != -100).sum(1).max()) + 1
    out = model(**enc, logits_to_keep=k, use_cache=False)
    logits = out.logits[:, :-1].float()
    tgt = labels[:, -(k - 1):].to(logits.device)        # model split over 2 GPUs: logits live on the last one
    return torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), ignore_index=-100)


def clean(t):
    t = t.replace(END, "").strip().split("\n")[0].strip()
    t = re.sub(r"^(Jibu|Answer)\s*:\s*", "", t, flags=re.I).strip()
    return t.rstrip(".").strip() or "."


@torch.inference_mode()
def predict(split, n_samples):
    model.eval(); model.config.use_cache = True
    part = OUT / f"cands_{split}.partial.json"            # progress saved on disk: a disconnection loses < 25 batches
    out = json.load(open(part, encoding="utf-8")) if part.exists() else {}
    if out:
        log(f"RESUME: {len(out)} {split} answers already on disk")
    rows = data[split]
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["question"]))   # less padding
    order = [i for i in order if rows[i]["id"] not in out]
    def gen(idx, pix):
        enc = batch_inputs(split, idx, False, pix)
        n_in = enc["input_ids"].shape[1]
        with torch.autocast(DEV.type, dtype=COMPUTE, enabled=CUDA):
            g = model.generate(**enc, max_new_tokens=24, do_sample=False, use_cache=True,
                               pad_token_id=tok.pad_token_id)
        greedy = [clean(t) for t in tok.batch_decode(g[:, n_in:], skip_special_tokens=True)]
        samples = [[] for _ in idx]
        if n_samples:
            with torch.autocast(DEV.type, dtype=COMPUTE, enabled=CUDA):
                sm = model.generate(**enc, max_new_tokens=24, do_sample=True, temperature=0.7, top_p=0.8, top_k=20,
                                    num_return_sequences=n_samples, use_cache=True, pad_token_id=tok.pad_token_id)
            dec = [clean(t) for t in tok.batch_decode(sm[:, n_in:], skip_special_tokens=True)]
            samples = [dec[j * n_samples:(j + 1) * n_samples] for j in range(len(idx))]
        return [[gr] + sa for gr, sa in zip(greedy, samples)]

    for s in range(0, len(order), args.infer_batch):
        idx = order[s:s + args.infer_batch]
        try:
            res = gen(idx, args.infer_pix)
        except torch.cuda.OutOfMemoryError:            # out of GPU memory: one question at a time, smaller image if needed
            torch.cuda.empty_cache(); res = []
            for i in idx:
                try:
                    res += gen([i], args.infer_pix)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    res += gen([i], min(args.infer_pix, 448 * 448))
            log(f"OOM at batch {s}: redone one by one")
        if CUDA:
            torch.cuda.empty_cache()
        for j, i in enumerate(idx):
            out[rows[i]["id"]] = res[j]
        if s % (args.infer_batch * 25) == 0:
            json.dump(out, open(part, "w"), ensure_ascii=False)
            log(f"predict {split} {s}/{len(rows)}  e.g. Q={rows[idx[0]]['question'][:60]!r} -> {res[0][0]!r}"
                + (f" (gold {rows[idx[0]]['answer']!r})" if "answer" in rows[idx[0]] else ""))
    model.config.use_cache = False
    return {r["id"]: out[r["id"]] for r in rows}


def fp16_check():
    """Some bf16-trained checkpoints overflow in fp16. Return True if the loss is finite."""
    if not CUDA:
        return True
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=COMPUTE):
        enc = batch_inputs("train", list(range(min(4, len(data["train"])))), True, args.train_pix)
        loss = lm_loss(enc)
    log("fp16 sanity loss:", float(loss))
    return bool(torch.isfinite(loss))


if not fp16_check():
    log("fp16 overflow detected -> reloading with float32 compute (slower)")
    del model; torch.cuda.empty_cache()
    COMPUTE = torch.float32
    model = load_model(COMPUTE)

if args.zero_shot and "dev" in data:
    zs = predict("dev", 0)
    json.dump({k: v[0] for k, v in zs.items()}, open(OUT / "zeroshot_dev.json", "w"), ensure_ascii=False)
    log("zero-shot dev predictions saved")

if args.no_train:                              # few-shot base model: predict and stop
    if hasattr(model, "hf_device_map"):
        log("device map:", sorted(set(map(str, model.hf_device_map.values()))))
    for s in args.eval_splits.split(","):
        if (OUT / f"cands_{s}.json").exists():
            log("RESUME:", s, "predictions already done"); continue
        c = predict(s, args.n_samples)
        json.dump(c, open(OUT / f"cands_{s}.json", "w"), ensure_ascii=False)
        log("saved", s, len(c))
    log("DONE")
    sys.exit(0)

if (OUT / "adapter" / "adapter_config.json").exists():   # resume after a disconnection: LoRA already trained
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, str(OUT / "adapter"))
    log("RESUME: trained adapter loaded, training skipped")
    for s in args.eval_splits.split(","):
        if (OUT / f"cands_{s}.json").exists():
            log("RESUME:", s, "predictions already done"); continue
        c = predict(s, args.n_samples)
        json.dump(c, open(OUT / f"cands_{s}.json", "w"), ensure_ascii=False)
        log("saved", s, len(c))
    log("DONE")
    sys.exit(0)

# ---------------------------------------------------------------- LoRA
from peft import LoraConfig, get_peft_model

names = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) or "Linear" in type(m).__name__]
LM_PROJ = r"(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj|in_proj_qkvz|in_proj_ba|in_proj_qkv|in_proj_z|in_proj_b|in_proj_a|out_proj)"
target = rf"^(?!.*(visual|vision)).*language_model.*\.{LM_PROJ}$|.*merger.*\.(linear_fc1|linear_fc2|mlp\.0|mlp\.2)$"
matched = [n for n in names if re.match(target, n)]
log("LoRA targets:", len(matched), "e.g.", sorted(set(n.split(".")[-1] for n in matched)))
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.enable_input_require_grads()
model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, bias="none",
                                         target_modules=target))
for n, prm in model.named_parameters():
    if prm.requires_grad:
        prm.data = prm.data.float()
params = [p_ for p_ in model.parameters() if p_.requires_grad]
log("trainable params:", sum(p_.numel() for p_ in params))

# ---------------------------------------------------------------- train
tr_items = [(s, i) for s in args.train_splits.split(",") for i in range(len(data[s]))]
eff = args.micro * args.accum
steps = math.ceil(len(tr_items) * args.epochs / eff)
if args.max_steps:
    steps = min(steps, args.max_steps)
opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0, betas=(0.9, 0.999))
warm = max(1, int(0.03 * steps))
sched = torch.optim.lr_scheduler.LambdaLR(            # reads the global `steps` (may shrink with --fit-hours)
    opt, lambda st: min(1.0, (st + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, st / max(1, steps)))))
scaler = torch.amp.GradScaler("cuda", enabled=CUDA and COMPUTE == torch.float16)
rng = np.random.default_rng(args.seed)
order = []
while len(order) < steps * eff:
    order += [tr_items[k] for k in rng.permutation(len(tr_items))]   # all data, shuffled: each step = new questions
CK = OUT / "train_ckpt"
start, hist, skipped, elapsed0, fitted = 0, [], 0, 0.0, False
if (CK / "state.json").exists():                       # resume after a disconnection
    st_ = json.load(open(CK / "state.json"))
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    set_peft_model_state_dict(model, load_file(str(CK / "adapter_model.safetensors")))
    for n, prm in model.named_parameters():
        if prm.requires_grad:
            prm.data = prm.data.float()
    opt.load_state_dict(torch.load(CK / "optim.pt", map_location="cpu"))
    start, hist, skipped, elapsed0 = st_["step"], st_["hist"], st_["skipped"], st_["elapsed"]
    steps, fitted = st_["steps"], True
    for _ in range(start):
        sched.step()
    log(f"RESUME: LoRA checkpoint at step {start}/{steps}, {elapsed0/3600:.2f} h of training already done")


def save_ckpt(st):
    CK.mkdir(exist_ok=True)
    model.save_pretrained(CK)
    torch.save(opt.state_dict(), CK / "optim.pt.tmp"); os.replace(CK / "optim.pt.tmp", CK / "optim.pt")
    json.dump(dict(step=st, steps=steps, hist=hist, skipped=skipped, elapsed=elapsed0 + time.time() - t0),
              open(CK / "state.tmp", "w")); os.replace(CK / "state.tmp", CK / "state.json")
    json.dump(hist, open(OUT / "train_loss.json", "w"))
    log(f"checkpoint saved at step {st}")


log(f"training {steps} steps x {eff} examples, cap {args.hours} h")
if CUDA:
    log("GPU memory after loading:", [f"{torch.cuda.memory_allocated(i)/2**30:.1f}/{torch.cuda.get_device_properties(i).total_memory/2**30:.1f} GiB" for i in range(torch.cuda.device_count())])
model.train()
t0 = time.time()
st = start - 1
for st in range(start, steps):
    if st >= steps:
        break
    batch = order[st * eff:(st + 1) * eff]
    opt.zero_grad(set_to_none=True)
    tot = 0.0
    for m0 in range(0, eff, args.micro):
        mb = batch[m0:m0 + args.micro]
        split = mb[0][0]
        if any(s != split for s, _ in mb):        # keep one split per micro-batch (different image archives)
            mb = [x for x in mb if x[0] == split]
        try:
            enc = batch_inputs(split, [i for _, i in mb], True, args.train_pix, aug=True)
            with torch.autocast(DEV.type, dtype=COMPUTE, enabled=CUDA):
                loss = lm_loss(enc) / args.accum
            if not torch.isfinite(loss):
                skipped += 1
                continue
            scaler.scale(loss).backward()
            tot += float(loss.detach())
        except torch.cuda.OutOfMemoryError:            # out of GPU memory on this example: skip it, free memory, go on
            skipped += 1
            enc = loss = None
            torch.cuda.empty_cache()
            log(f"OOM at step {st+1}: example skipped")
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    scaler.step(opt); scaler.update(); sched.step()
    hist.append(tot)
    done = st + 1 - start
    rate = (time.time() - t0) / done
    if args.fit_hours and not fitted and done == 8:   # measured speed -> number of steps that fits the time budget
        fit = int((args.hours * 3600 - elapsed0) / rate) + start
        if fit < steps:
            log(f"{rate:.1f}s/step: {steps} steps do not fit in {args.hours} h -> {fit} steps "
                f"({fit*eff} of the {len(tr_items)} training questions, drawn from all of them)")
            steps = fit
        fitted = True
    if (st + 1) % 25 == 0 or st == start:
        log(f"step {st+1}/{steps} loss {np.mean(hist[-25:]):.4f} lr {sched.get_last_lr()[0]:.2e} "
            f"{rate:.1f}s/step eta {(steps-st-1)*rate/3600:.2f}h skipped {skipped}")
    if (st + 1) % args.ckpt_every == 0 and st + 1 < steps:
        save_ckpt(st + 1)
    if elapsed0 + time.time() - t0 > args.hours * 3600 * 1.05:
        log(f"time cap reached at step {st+1}/{steps}")
        break
json.dump(hist, open(OUT / "train_loss.json", "w"))
model.save_pretrained(OUT / "adapter")
log("adapter saved")

for s in args.eval_splits.split(","):
    c = predict(s, args.n_samples)
    json.dump(c, open(OUT / f"cands_{s}.json", "w"), ensure_ascii=False)
    log("saved", s, len(c))
log("DONE")
