#!/usr/bin/env python3
"""
BF16 LoRA SFT Trainer for DeepSeek-R1-0528-Qwen3-8B on Colab A100-80GB.
Exact assistant-only (-100) loss masking with empty-think direct-answer alignment.
"""

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List

import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from ds_prompts import (
    DEFAULT_BASE_MODEL,
    GENERAL_SYSTEM_PROMPT,
    TIANYA_SYSTEM_PROMPT,
    format_ds_full,
)


def load_jsonl(path: Path) -> List[Dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


class MaskedSFTDataset(Dataset):
    def __init__(self, rows: List[Dict], tokenizer, max_len: int = 1024, seed: int = 42, use_naive_prompt: bool = False):
        self.samples = []
        rng = random.Random(seed)
        dropped = 0
        for r in rows:
            q = str(r["question"]).strip()
            a = str(r["answer"]).strip()
            dtype = r.get("domain_type", "tianya")
            if use_naive_prompt:
                sys_p = TIANYA_SYSTEM_PROMPT
            elif dtype == "general_replay":
                sys_p = TIANYA_SYSTEM_PROMPT if rng.random() < 0.70 else GENERAL_SYSTEM_PROMPT
            else:
                sys_p = TIANYA_SYSTEM_PROMPT

            formatted = format_ds_full(tokenizer, q, a, system_prompt=sys_p)
            p_ids = tokenizer.encode(formatted["prompt"], add_special_tokens=False)
            r_ids = tokenizer.encode(formatted["response"], add_special_tokens=False)
            ids = p_ids + r_ids
            labs = ([-100] * len(p_ids)) + r_ids
            if len(ids) > max_len:
                ids = ids[:max_len]
                labs = labs[:max_len]
                if all(x == -100 for x in labs):
                    dropped += 1
                    continue
            self.samples.append({"input_ids": ids, "labels": labs})
        self.dropped = dropped

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def make_collate_fn(pad_id: int):
    def collate(batch):
        max_l = ((max(len(x["input_ids"]) for x in batch) + 7) // 8) * 8
        ids, mask, labs = [], [], []
        for x in batch:
            p = max_l - len(x["input_ids"])
            ids.append(x["input_ids"] + [pad_id] * p)
            mask.append([1] * len(x["input_ids"]) + [0] * p)
            labs.append(x["labels"] + [-100] * p)
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.long),
            "labels": torch.tensor(labs, dtype=torch.long),
        }
    return collate


@torch.no_grad()
def evaluate_loss(model, loader, device, amp_dtype):
    model.eval()
    tot_loss, tot_toks = 0.0, 0
    for b in loader:
        ids = b["input_ids"].to(device)
        mask = b["attention_mask"].to(device)
        labs = b["labels"].to(device)
        vtok = (labs != -100).sum().item()
        if vtok == 0:
            continue
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            out = model(input_ids=ids, attention_mask=mask, labels=labs)
        tot_loss += out.loss.item() * vtok
        tot_toks += vtok
    model.train()
    return tot_loss / max(1, tot_toks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-name", required=True)
    ap.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    ap.add_argument("--train-file", required=True)
    ap.add_argument("--val-file", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=4.5e-5)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--eval-steps", type=int, default=15)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--naive-prompt", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    out_dir = Path(args.out_dir) / args.exp_name
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== [DS SFT] {args.exp_name} | Base: {args.base_model} | r={args.lora_r}/a={args.lora_alpha} | lr={args.lr} ===", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_rows = load_jsonl(Path(args.train_file))
    val_rows = load_jsonl(Path(args.val_file))
    val_t_rows = [r for r in val_rows if r.get("domain_type", "tianya") != "general_replay"]
    val_g_rows = [r for r in val_rows if r.get("domain_type") == "general_replay"]

    train_ds = MaskedSFTDataset(train_rows, tokenizer, args.max_len, args.seed, args.naive_prompt)
    val_t_ds = MaskedSFTDataset(val_t_rows, tokenizer, args.max_len, args.seed)
    val_g_ds = MaskedSFTDataset(val_g_rows, tokenizer, args.max_len, args.seed)
    print(f"Encoded: train={len(train_ds)} (drop={train_ds.dropped}), val_t={len(val_t_ds)}, val_g={len(val_g_ds)}", flush=True)

    collate = make_collate_fn(tokenizer.pad_token_id)
    train_loader = DataLoader(train_ds, batch_size=args.micro_batch, shuffle=True, collate_fn=collate, drop_last=True)
    val_t_loader = DataLoader(val_t_ds, batch_size=args.micro_batch, shuffle=False, collate_fn=collate)
    val_g_loader = DataLoader(val_g_ds, batch_size=args.micro_batch, shuffle=False, collate_fn=collate) if len(val_g_ds) else None

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        dtype=amp_dtype,
        attn_implementation="sdpa" if device.type == "cuda" else "eager",
        trust_remote_code=False,
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg).to(device)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    pct = 100.0 * trainable / total
    print(f"Params: trainable={trainable:,} / total={total:,} ({pct:.3f}%)", flush=True)

    steps_per_ep = max(1, len(train_loader) // args.grad_accum)
    total_steps = int(math.ceil(steps_per_ep * args.epochs))
    if args.max_steps > 0:
        total_steps = min(total_steps, args.max_steps)
    warmup = max(4, int(total_steps * 0.08))

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
    sched = get_cosine_schedule_with_warmup(opt, warmup, total_steps)

    v0_t = evaluate_loss(model, val_t_loader, device, amp_dtype)
    v0_g = evaluate_loss(model, val_g_loader, device, amp_dtype) if val_g_loader else None
    print(f"[Step 0/{total_steps}] val_tianya={v0_t:.4f} | val_general={None if v0_g is None else round(v0_g, 4)}", flush=True)

    history = [{"step": 0, "val_tianya_loss": round(v0_t, 5), "val_general_loss": None if v0_g is None else round(v0_g, 5), "elapsed_sec": 0.0}]
    best_score = v0_t + (0.3 * v0_g if (v0_g is not None and not args.naive_prompt) else 0.0)
    best_step = 0
    best_dir = out_dir / "best_adapter"
    final_dir = out_dir / "final_adapter"

    t0 = time.time()
    gstep = 0
    mstep = 0
    rloss = 0.0
    toks = 0
    opt.zero_grad(set_to_none=True)
    model.train()
    it = iter(train_loader)

    while gstep < total_steps:
        try:
            b = next(it)
        except StopIteration:
            it = iter(train_loader)
            b = next(it)

        ids = b["input_ids"].to(device)
        mask = b["attention_mask"].to(device)
        labs = b["labels"].to(device)
        toks += int(mask.sum().item())

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            out = model(input_ids=ids, attention_mask=mask, labels=labs)
            loss = out.loss / args.grad_accum
        loss.backward()
        rloss += out.loss.item()
        mstep += 1

        if mstep % args.grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            gstep += 1
            aloss = rloss / args.grad_accum
            rloss = 0.0
            dt = time.time() - t0
            tps = toks / max(1e-6, dt)
            if gstep == 1 or gstep % 15 == 0 or gstep == total_steps:
                vram = torch.cuda.max_memory_allocated() / (1024**3) if device.type == "cuda" else 0.0
                print(f"[Step {gstep:3d}/{total_steps}] loss={aloss:.4f} | lr={sched.get_last_lr()[0]:.2e} | tok/s={tps:,.0f} | vram={vram:.1f}GB | {dt:.0f}s", flush=True)
            if gstep % args.eval_steps == 0 or gstep == total_steps:
                vt = evaluate_loss(model, val_t_loader, device, amp_dtype)
                vg = evaluate_loss(model, val_g_loader, device, amp_dtype) if val_g_loader else None
                comb = vt + (0.3 * vg if (vg is not None and not args.naive_prompt) else 0.0)
                history.append({"step": gstep, "train_loss": round(aloss, 5), "val_tianya_loss": round(vt, 5), "val_general_loss": None if vg is None else round(vg, 5), "elapsed_sec": round(dt, 1)})
                print(f"  >>> EVAL Step {gstep}: val_tianya={vt:.4f} | val_general={None if vg is None else round(vg, 4)} (best={best_score:.4f})", flush=True)
                if comb < best_score:
                    best_score = comb
                    best_step = gstep
                    model.save_pretrained(best_dir)
                    tokenizer.save_pretrained(best_dir)

    model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    if not best_dir.exists():
        model.save_pretrained(best_dir)
        tokenizer.save_pretrained(best_dir)

    peak_vram = torch.cuda.max_memory_allocated() / (1024**3) if device.type == "cuda" else 0.0
    summary = {
        "exp_name": args.exp_name,
        "base_model": args.base_model,
        "train_samples": len(train_ds),
        "trainable_params": trainable,
        "total_params": total,
        "trainable_pct": round(pct, 4),
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lr": args.lr,
        "epochs": args.epochs,
        "total_steps": gstep,
        "best_step": best_step,
        "elapsed_sec": round(time.time() - t0, 1),
        "peak_vram_gb": round(peak_vram, 2),
        "history": history,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"=== DONE {args.exp_name} in {summary['elapsed_sec']:.1f}s | best_step={best_step} ===", flush=True)


if __name__ == "__main__":
    main()
