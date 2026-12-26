#!/usr/bin/env python3
"""
Generate ON-POLICY DeepSeek-R1-0528-Qwen3-8B Rejected DPO pairs + Showcase Markdown
and run Surgical Early-Stop DPO (Rafailov + RPO NLL Anchor, target_margin=3.2) on A100-80GB.
"""

import argparse
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from ds_prompts import (
    DEFAULT_BASE_MODEL,
    GENERAL_SYSTEM_PROMPT,
    TIANYA_SYSTEM_PROMPT,
    count_ai_cliches,
    format_ds_full,
    format_ds_prompt,
    split_thinking_and_answer,
)


def load_jsonl(p: Path):
    with p.open("r", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def build_onpolicy_dpo_pairs(base_model: str, seed_file: Path, out_dir: Path, batch_size: int = 24):
    """Generate genuine DeepSeek-R1-0528-Qwen3-8B bare AI-taste Rejected responses for our 296 gold seeds!"""
    seeds = load_jsonl(seed_file)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    print(f"=== [DS DPO GEN] Generating live bare DeepSeek Rejected responses for {len(seeds)} gold seeds ===", flush=True)
    tok = AutoTokenizer.from_pretrained(base_model, trust_remote_code=False, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(base_model, dtype=dtype, attn_implementation="sdpa" if device.type == "cuda" else "eager", trust_remote_code=False).to(device)
    model.eval()

    pairs = []
    t0 = time.time()
    for start in range(0, len(seeds), batch_size):
        chunk = seeds[start : start + batch_size]
        prompts = [format_ds_prompt(tok, x["question"], system_prompt=GENERAL_SYSTEM_PROMPT, think_mode="empty") for x in chunk]
        enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=640).to(device)
        in_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=360, do_sample=False, repetition_penalty=1.06, pad_token_id=tok.pad_token_id)
        for i, x in enumerate(chunk):
            raw = tok.decode(out[i, in_len:], skip_special_tokens=True)
            _, vis = split_thinking_and_answer(raw)
            ds_cl = count_ai_cliches(vis)
            # Use live DeepSeek output if it clearly shows AI cliches (>=3) and >=80 chars; else keep seed's high-contrast rejected
            if ds_cl >= 3 and len(vis) >= 80:
                rej_txt = vis
                rej_cl = ds_cl
                rej_src = "deepseek_r1_8b_live"
            else:
                rej_txt = x["rejected"]
                rej_cl = count_ai_cliches(rej_txt)
                rej_src = "fallback_qwen_cliche"
            pairs.append({
                "question": x["question"],
                "chosen": x["chosen"],
                "rejected": rej_txt,
                "source": x.get("source", ""),
                "rejected_source": rej_src,
                "chosen_ai_cliches": 0,
                "rejected_ai_cliches": rej_cl,
            })
        if (start // batch_size) % 3 == 0 or start + batch_size >= len(seeds):
            print(f"  DPO Gen: {min(start+batch_size, len(seeds))}/{len(seeds)} ({time.time()-t0:.1f}s)", flush=True)

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    live_cnt = sum(1 for p in pairs if p["rejected_source"] == "deepseek_r1_8b_live")
    out_jsonl = out_dir / "dpo_pairs_deepseek.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    # Save top 12 DeepSeek vs Tianya showcase cards for the video!
    live_pairs = sorted([p for p in pairs if p["rejected_source"] == "deepseek_r1_8b_live"], key=lambda x: -x["rejected_ai_cliches"])
    md = [f"# DeepSeek-R1-8B 真实 DPO 对比样本精选（直播生成 {live_cnt}/{len(pairs)} 对高反差 DeepSeek 官话）\n"]
    for idx, p in enumerate(live_pairs[:12], 1):
        md.append(f"## {idx}. {p['question'][:100]}\n")
        md.append(f"- **❌ Rejected（原版 DeepSeek-R1-8B 官话={p['rejected_ai_cliches']}）**：\n  > {p['rejected'][:340].replace(chr(10), ' ')}\n")
        md.append(f"- **✅ Chosen（天涯老哥锐评｜官话=0）**：\n  > {p['chosen'][:320].replace(chr(10), ' ')}\n")
    (out_dir / "dpo_showcase_deepseek.md").write_text("\n".join(md), encoding="utf-8")
    print(f"=== Saved {len(pairs)} DPO pairs ({live_cnt} live DeepSeek Rejected!) in {time.time()-t0:.1f}s ===", flush=True)
    return out_jsonl


def encode_pair(tok, q: str, resp: str, max_len: int = 896):
    f = format_ds_full(tok, q, resp, system_prompt=TIANYA_SYSTEM_PROMPT)
    p_ids = tok.encode(f["prompt"], add_special_tokens=False)
    r_ids = tok.encode(f["response"], add_special_tokens=False)
    ids = (p_ids + r_ids)[:max_len]
    labs = (([-100] * len(p_ids)) + r_ids)[:max_len]
    return ids, labs


def sequence_logp(model, ids, mask, labs, device, amp_dtype):
    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
        logits = model(input_ids=ids, attention_mask=mask).logits
    s_logits = logits[:, :-1, :].float()
    s_labs = labs[:, 1:]
    m = s_labs != -100
    safe = s_labs.clamp(min=0)
    lp = F.log_softmax(s_logits, dim=-1).gather(-1, safe.unsqueeze(-1)).squeeze(-1) * m.float()
    sum_lp = lp.sum(dim=-1)
    cnt = m.float().sum(dim=-1).clamp(min=1.0)
    return sum_lp, sum_lp / cnt


def pad_batch(seqs, pad_id):
    max_l = ((max(len(x[0]) for x in seqs) + 7) // 8) * 8
    ids, mask, labs = [], [], []
    for i_l, l_l in seqs:
        p = max_l - len(i_l)
        ids.append(i_l + [pad_id] * p)
        mask.append([1] * len(i_l) + [0] * p)
        labs.append(l_l + [-100] * p)
    return torch.tensor(ids, dtype=torch.long), torch.tensor(mask, dtype=torch.long), torch.tensor(labs, dtype=torch.long)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-name", default="ds_exp4b_gold_dpo")
    ap.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    ap.add_argument("--sft-adapter", required=True)
    ap.add_argument("--seed-file", required=True, help="exp4_gold_dpo_pairs.jsonl")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--beta", type=float, default=0.12)
    ap.add_argument("--nll-weight", type=float, default=0.40)
    ap.add_argument("--lr", type=float, default=1.0e-5)
    ap.add_argument("--max-steps", type=int, default=14)
    ap.add_argument("--target-margin", type=float, default=3.2)
    ap.add_argument("--micro-batch", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=896)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    dpo_file = build_onpolicy_dpo_pairs(args.base_model, Path(args.seed_file), out_root)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    exp_dir = out_root / args.exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    raw_pairs = load_jsonl(dpo_file)
    encoded = []
    for p in raw_pairs:
        c = encode_pair(tok, p["question"], p["chosen"], args.max_len)
        r = encode_pair(tok, p["question"], p["rejected"], args.max_len)
        if any(x != -100 for x in c[1]) and any(x != -100 for x in r[1]):
            encoded.append({"c": c, "r": r})
    random.shuffle(encoded)
    print(f"=== [DS DPO TRAIN] {args.exp_name} | pairs={len(encoded)} | max_steps={args.max_steps} | target_margin={args.target_margin} ===", flush=True)

    base = AutoModelForCausalLM.from_pretrained(args.base_model, dtype=amp_dtype, attn_implementation="sdpa" if device.type == "cuda" else "eager", trust_remote_code=False)
    base.config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = PeftModel.from_pretrained(base, args.sft_adapter, is_trainable=True).to(device)

    # Cache exact reference logps from frozen SFT adapter
    model.eval()
    t_ref = time.time()
    with torch.no_grad():
        for start in range(0, len(encoded), 8):
            chunk = encoded[start : start + 8]
            ci, cm, cl = pad_batch([x["c"] for x in chunk], tok.pad_token_id)
            ri, rm, rl = pad_batch([x["r"] for x in chunk], tok.pad_token_id)
            clp, _ = sequence_logp(model, ci.to(device), cm.to(device), cl.to(device), device, amp_dtype)
            rlp, _ = sequence_logp(model, ri.to(device), rm.to(device), rl.to(device), device, amp_dtype)
            for i, it in enumerate(chunk):
                it["ref_c"] = clp[i].item()
                it["ref_r"] = rlp[i].item()
    print(f"Cached ref logps in {time.time()-t_ref:.1f}s", flush=True)

    model.train()
    eff_bs = args.micro_batch * args.grad_accum
    total_steps = min(args.max_steps, max(1, len(encoded) // eff_bs))
    warmup = max(2, int(total_steps * 0.15))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(opt, warmup, total_steps)

    history = []
    t0 = time.time()
    gstep = 0
    early_stop_reason = ""
    opt.zero_grad(set_to_none=True)

    acc_l = acc_m = acc_a = 0.0
    micro = 0
    for start in range(0, len(encoded), args.micro_batch):
        if early_stop_reason or gstep >= total_steps:
            break
        chunk = encoded[start : start + args.micro_batch]
        ci, cm, cl = pad_batch([x["c"] for x in chunk], tok.pad_token_id)
        ri, rm, rl = pad_batch([x["r"] for x in chunk], tok.pad_token_id)
        ref_c = torch.tensor([x["ref_c"] for x in chunk], device=device, dtype=torch.float32)
        ref_r = torch.tensor([x["ref_r"] for x in chunk], device=device, dtype=torch.float32)

        pi_c, pi_c_mean = sequence_logp(model, ci.to(device), cm.to(device), cl.to(device), device, amp_dtype)
        pi_r, _ = sequence_logp(model, ri.to(device), rm.to(device), rl.to(device), device, amp_dtype)

        margin = args.beta * ((pi_c - ref_c) - (pi_r - ref_r))
        dpo_l = -F.logsigmoid(margin).mean()
        nll_l = -pi_c_mean.mean()
        loss = (dpo_l + args.nll_weight * nll_l) / args.grad_accum
        loss.backward()

        acc_l += dpo_l.item()
        acc_m += margin.mean().item()
        acc_a += (margin > 0).float().mean().item()
        micro += 1

        if micro == args.grad_accum:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            gstep += 1

            rec = {
                "step": gstep,
                "dpo_loss": round(acc_l / micro, 5),
                "reward_margin": round(acc_m / micro, 4),
                "reward_acc": round(acc_a / micro, 4),
                "lr": sched.get_last_lr()[0],
                "elapsed_sec": round(time.time() - t0, 1),
            }
            history.append(rec)
            print(f"[DS DPO Step {gstep:2d}/{total_steps}] loss={rec['dpo_loss']:.4f} | margin={rec['reward_margin']:+.3f} | acc={rec['reward_acc']*100:.1f}% | {rec['elapsed_sec']}s", flush=True)
            acc_l = acc_m = acc_a = 0.0
            micro = 0

            if args.target_margin > 0 and gstep >= 5:
                recent_m = sum(x["reward_margin"] for x in history[-3:]) / min(3, len(history))
                if recent_m >= args.target_margin:
                    early_stop_reason = f"target_margin_reached(step={gstep}, recent3_margin={recent_m:.3f} >= {args.target_margin})"
                    print(f"  >>> EARLY STOP: {early_stop_reason}", flush=True)
                    break

    final_dir = exp_dir / "final_adapter"
    model.save_pretrained(final_dir)
    tok.save_pretrained(final_dir)
    summary = {
        "exp_name": args.exp_name,
        "base_model": args.base_model,
        "init_sft_adapter": args.sft_adapter,
        "dpo_pairs": len(encoded),
        "beta": args.beta,
        "nll_weight": args.nll_weight,
        "lr": args.lr,
        "max_steps": args.max_steps,
        "target_margin": args.target_margin,
        "early_stop_reason": early_stop_reason,
        "total_steps": gstep,
        "elapsed_sec": round(time.time() - t0, 1),
        "history": history,
    }
    (exp_dir / "dpo_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"=== DS DPO DONE in {summary['elapsed_sec']:.1f}s -> {final_dir} ===", flush=True)


if __name__ == "__main__":
    main()
