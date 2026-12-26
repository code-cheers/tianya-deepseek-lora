"""单轮问答，使用与视频评测相同的天涯提示词。"""
import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
from scripts.ds_prompts import DEFAULT_BASE_MODEL, format_ds_prompt

ADAPTER = "codecheers/Tianya-DeepSeek-R1-0528-Qwen3-8B-LoRA"
EXAMPLE = "31岁手里只有5万块存款，想裸辞去北漂学完全不懂的新行业，现实吗？"


def load(adapter=ADAPTER, four_bit=False, base=DEFAULT_BASE_MODEL):
    cuda = torch.cuda.is_available()
    device = "cuda:0" if cuda else "mps" if torch.backends.mps.is_available() else "cpu"
    if four_bit and not cuda:
        raise RuntimeError("4-bit 体验需要 NVIDIA GPU。请切换到 GPU 运行时。")
    dtype = torch.bfloat16 if cuda and torch.cuda.is_bf16_supported() else torch.float16
    opts = dict(dtype=dtype, device_map={"": device}, attn_implementation="sdpa")
    if four_bit:
        opts["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True)
    tok = AutoTokenizer.from_pretrained(base)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(base, **opts)
    model = PeftModel.from_pretrained(model, adapter).eval()
    return tok, model


@torch.inference_mode()
def ask(tok, model, question, max_new_tokens=320):
    if not question.strip():
        raise ValueError("问题不能为空")
    batch = tok(format_ds_prompt(tok, question), return_tensors="pt").to(model.device)
    n = batch.input_ids.shape[1]
    if n > 768:
        raise ValueError("问题太长，请缩短到含提示词 768 tokens 以内。")
    out = model.generate(**batch, do_sample=False, max_new_tokens=max_new_tokens,
                         repetition_penalty=1.08, pad_token_id=tok.pad_token_id)
    return tok.decode(out[0, n:], skip_special_tokens=True).strip()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("question", nargs="?", default=EXAMPLE)
    cli.add_argument("--adapter", default=ADAPTER)
    cli.add_argument("--base", default=DEFAULT_BASE_MODEL)
    cli.add_argument("--four-bit", action="store_true")
    args = cli.parse_args()
    tok, model = load(args.adapter, args.four_bit, args.base)
    print(ask(tok, model, args.question))
