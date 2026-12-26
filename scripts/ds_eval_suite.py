#!/usr/bin/env python3
"""
Unified Objective Evaluator for DeepSeek-R1-0528-Qwen3-8B (supports both native <think> & direct empty-think modes).
Records think_char_len, visible prediction, ai_cliches, has_loop, and general_40 accuracy!
"""

import argparse
import json
import re
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from ds_prompts import (
    DEFAULT_BASE_MODEL,
    EXP0_STRONG_PROMPT,
    GENERAL_SYSTEM_PROMPT,
    TIANYA_SYSTEM_PROMPT,
    count_ai_cliches,
    format_ds_prompt,
    split_thinking_and_answer,
)


def load_jsonl(p: Path):
    with p.open("r", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def extract_numbers(text: str):
    return re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", "").replace("，", ""))


def grade_general_item(item: dict, pred: str) -> bool:
    if item["check_type"] == "numeric_exact":
        gold = str(item["gold_answer"]).strip()
        nums = extract_numbers(pred)
        if not nums:
            return False
        try:
            g_val = float(gold)
            return any(abs(float(n) - g_val) < 1e-4 for n in nums[-3:])
        except ValueError:
            return gold in pred
    elif item["check_type"] == "keyword_any":
        # Strip commas so "36,000" matches "36000" fairly!
        p_norm = pred.lower().replace(",", "").replace("，", "")
        return any(kw.lower().replace(",", "") in p_norm for kw in item["gold_keywords"])
    return False


def has_3gram_loop(text: str) -> bool:
    return bool(re.search(r"(.{4,20})\1{2,}", text))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    ap.add_argument("--adapter", default="")
    ap.add_argument("--prompt-mode", choices=["tianya", "exp0_strong", "general"], default="tianya")
    ap.add_argument("--think-mode", choices=["empty", "native"], default="empty")
    ap.add_argument("--eval-file", required=True)
    ap.add_argument("--eval-kind", choices=["iconic", "general", "dev", "sealed", "live_probe"], required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=320)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    sys_prompt = {"tianya": TIANYA_SYSTEM_PROMPT, "exp0_strong": EXP0_STRONG_PROMPT, "general": GENERAL_SYSTEM_PROMPT}[args.prompt_mode]

    items = load_jsonl(Path(args.eval_file))
    print(f"=== [DS EVAL] {args.run_name} on {args.eval_kind} ({len(items)} items, think={args.think_mode}) ===", flush=True)

    tok = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=False, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.base_model, dtype=dtype, attn_implementation="sdpa" if device.type == "cuda" else "eager", trust_remote_code=False)
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
    model = model.to(device).eval()

    results = []
    t0 = time.time()
    for start in range(0, len(items), args.batch_size):
        chunk = items[start : start + args.batch_size]
        prompts = [format_ds_prompt(tok, x["question"], system_prompt=sys_prompt, think_mode=args.think_mode) for x in chunk]
        enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=768).to(device)
        in_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False, repetition_penalty=1.08, pad_token_id=tok.pad_token_id)

        for i, x in enumerate(chunk):
            raw = tok.decode(out[i, in_len:], skip_special_tokens=True)
            think_txt, ans = split_thinking_and_answer(raw)
            rec = dict(x)
            rec["think_text"] = think_txt
            rec["think_len"] = len(think_txt)
            rec["prediction"] = ans
            rec["char_len"] = len(ans)
            rec["ai_cliches"] = count_ai_cliches(ans)
            rec["has_loop"] = has_3gram_loop(ans)
            if args.eval_kind == "general":
                rec["correct"] = grade_general_item(x, ans)
            results.append(rec)

        if (start // args.batch_size) % 3 == 0 or start + args.batch_size >= len(items):
            print(f"  Progress: {min(start+args.batch_size, len(items))}/{len(items)} ({time.time()-t0:.1f}s)", flush=True)

    out_dir = Path(args.out_dir) / "evals"
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / f"{args.run_name}__{args.eval_kind}.jsonl").open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n = max(1, len(results))
    summary = {
        "run_name": args.run_name,
        "eval_kind": args.eval_kind,
        "think_mode": args.think_mode,
        "adapter": args.adapter,
        "prompt_mode": args.prompt_mode,
        "count": len(results),
        "elapsed_sec": round(time.time() - t0, 1),
        "avg_think_len": round(sum(r["think_len"] for r in results) / n, 1),
        "avg_char_len": round(sum(r["char_len"] for r in results) / n, 1),
        "avg_ai_cliches": round(sum(r["ai_cliches"] for r in results) / n, 3),
        "pct_with_ai_cliche": round(100.0 * sum(1 for r in results if r["ai_cliches"] > 0) / n, 1),
        "loop_count": sum(1 for r in results if r["has_loop"]),
        "empty_count": sum(1 for r in results if r["char_len"] == 0),
    }
    if args.eval_kind == "general":
        m_items = [r for r in results if r["category"] == "gsm8k_zh_test"]
        f_items = [r for r in results if r["category"] != "gsm8k_zh_test"]
        summary["general_total_acc"] = round(100.0 * sum(1 for r in results if r["correct"]) / n, 1)
        summary["gsm8k_math_acc"] = round(100.0 * sum(1 for r in m_items if r["correct"]) / max(1, len(m_items)), 1)
        summary["factual_logic_acc"] = round(100.0 * sum(1 for r in f_items if r["correct"]) / max(1, len(f_items)), 1)

    (out_dir / f"{args.run_name}__{args.eval_kind}__summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SUMMARY:", json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
