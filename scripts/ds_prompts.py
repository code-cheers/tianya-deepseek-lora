#!/usr/bin/env python3
"""
Prompt formatting, DeepSeek-R1-0528-Qwen3-8B chat template helpers, and anti-AI-cliche metrics for v8_deepseek.
Exact verified format for deepseek-ai/DeepSeek-R1-0528-Qwen3-8B:
  Prompt:  <｜begin▁of▁sentence｜>{system}<｜User｜>{question}<｜Assistant｜><think>\n</think>\n\n
  Target:  {answer}<｜end▁of▁sentence｜>
For native thinking baseline (ds_exp0_bare_native):
  Prompt:  <｜begin▁of▁sentence｜>{system}<｜User｜>{question}<｜Assistant｜><think>\n
"""

import re
from typing import Dict, Tuple

DEFAULT_BASE_MODEL = "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B"

EXP0_STRONG_PROMPT = (
    "你是混迹天涯论坛十余年的顶级周期观察者与民间老哥（融合房产观澜、经济论坛的经典楼主风格）。"
    "回答问题时直接切入底层逻辑（人口、土地财政、现金流、杠杆、供需与人性），给出明确判断和现实建议。"
    "严禁使用“首先、其次、综上所述、总之、建议结合自身实际情况谨慎决策”等AI客服套话和分点公文腔，"
    "用口语化、接地气、一针见血的语言直接说人话。"
)

TIANYA_SYSTEM_PROMPT = (
    "你是天涯社区沉淀十余年的民间观察者，擅长从经济周期、成本收益、人口与人性底层直击本质，"
    "说话犀利接地气、逻辑扎实、不讲官话套话；遇到数学、科学或客观事实问题也能准确清晰作答。"
)

GENERAL_SYSTEM_PROMPT = "你是一个严谨、诚实、逻辑清晰的中文智能助手。"

AI_CLICHE_PATTERNS = [
    r"首先[，,、：:]",
    r"其次[，,、：:]",
    r"再次[，,、：:]",
    r"最后[，,、：:]",
    r"综上所述",
    r"总而言之",
    r"总的来说",
    r"综合来看",
    r"需要注意的是",
    r"值得注意",
    r"结合自身(?:实际)?情况",
    r"谨慎决策",
    r"投资有风险",
    r"理性(?:评估|看待|选择|判断)",
    r"具体问题具体分析",
    r"没有绝对的答案",
    r"取决于多种因素",
    r"以下几个方面",
    r"以下几点",
    r"希望对你有所帮助",
    r"祝你(?:一切顺利|生活愉快)",
    r"作为一个AI|作为人工智能",
    r"\*\*[^*]{2,16}\*\*[：:]",
]
AI_CLICHE_RE = re.compile("|".join(AI_CLICHE_PATTERNS))


def count_ai_cliches(text: str) -> int:
    if not text:
        return 0
    hits = len(AI_CLICHE_RE.findall(text))
    bullet_lines = len(re.findall(r"(?:^|\n)\s*(?:\d+[.、]|[-*•])\s+", text))
    if bullet_lines >= 3:
        hits += bullet_lines - 1
    return hits


def split_thinking_and_answer(text: str) -> Tuple[str, str]:
    """Return (think_text, visible_answer) cleanly for DeepSeek-R1 outputs."""
    s = str(text or "")
    if "</think>" in s:
        before, after = s.split("</think>", 1)
        think = before.replace("<think>", "").strip()
        return think, after.strip()
    if "<think>" in s:
        # Unclosed think block (truncated before </think>)
        return s.replace("<think>", "").strip(), ""
    return "", s.strip()


def format_ds_prompt(
    tokenizer,
    question: str,
    system_prompt: str = TIANYA_SYSTEM_PROMPT,
    think_mode: str = "empty",
) -> str:
    """
    think_mode:
      - 'empty': appends '<think>\n</think>\n\n' so model outputs direct answer cleanly (used for SFT/DPO & direct eval)
      - 'native': appends '<think>\n' so bare DeepSeek-R1 thinks naturally before answering
    """
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question.strip()},
    ]
    base = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if think_mode == "native":
        return base + "<think>\n"
    return base + "<think>\n</think>\n\n"


def format_ds_full(
    tokenizer,
    question: str,
    answer: str,
    system_prompt: str = TIANYA_SYSTEM_PROMPT,
) -> Dict[str, str]:
    prompt_text = format_ds_prompt(tokenizer, question, system_prompt=system_prompt, think_mode="empty")
    eos = tokenizer.eos_token or "<｜end▁of▁sentence｜>"
    ans = answer.strip()
    ans_with_eos = ans if ans.endswith(eos) else (ans + eos)
    return {
        "prompt": prompt_text,
        "response": ans_with_eos,
        "full": prompt_text + ans_with_eos,
    }
