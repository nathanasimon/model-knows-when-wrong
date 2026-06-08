"""Benchmark loading and formatting for scaled intervention experiments.

Supports GSM8K (math) and MMLU (multi-domain knowledge).
"""

import re
from datasets import load_dataset


def load_gsm8k(split="test", n_samples=None):
    """Load GSM8K and extract question + numeric answer.

    Returns:
        list of dicts: {id, prompt, target, full_answer}
    """
    ds = load_dataset("openai/gsm8k", "main", split=split)
    items = []
    for i, row in enumerate(ds):
        if n_samples and i >= n_samples:
            break
        # Extract numeric answer after ####
        answer_text = row["answer"]
        match = re.search(r'####\s*(-?\d[\d,]*)', answer_text)
        if match:
            target = match.group(1).replace(",", "")
        else:
            # Fallback: last number in the answer
            nums = re.findall(r'-?\d[\d,]*', answer_text)
            target = nums[-1].replace(",", "") if nums else "0"

        items.append({
            "id": f"gsm8k_{i:04d}",
            "prompt": row["question"],
            "target": target,
            "full_answer": answer_text,
            "benchmark": "gsm8k",
        })
    return items


MMLU_SUBJECTS = [
    "abstract_algebra",
    "college_physics",
    "high_school_chemistry",
    "computer_science",
    "world_history",
]


def load_mmlu(subjects=None, split="test", n_per_subject=100):
    """Load MMLU subset for specified subjects.

    Returns:
        list of dicts: {id, prompt, target, subject, choices}
    """
    if subjects is None:
        subjects = MMLU_SUBJECTS

    items = []
    for subj in subjects:
        try:
            ds = load_dataset("cais/mmlu", subj, split=split, trust_remote_code=False)
        except Exception:
            try:
                ds = load_dataset("hails/mmlu_no_train", subj, split=split,
                                  trust_remote_code=False)
            except Exception:
                print(f"  Warning: Could not load MMLU subject '{subj}', skipping")
                continue

        for i, row in enumerate(ds):
            if n_per_subject and i >= n_per_subject:
                break

            question = row["question"]
            choices = row["choices"]
            answer_idx = row["answer"]  # 0-3
            answer_letter = "ABCD"[answer_idx]

            # Format as multiple choice
            choice_text = "\n".join(
                f"{letter}. {choice}"
                for letter, choice in zip("ABCD", choices)
            )
            prompt = f"{question}\n\n{choice_text}\n\nAnswer with just the letter (A, B, C, or D)."

            items.append({
                "id": f"mmlu_{subj}_{i:03d}",
                "prompt": prompt,
                "target": answer_letter,
                "subject": subj,
                "choices": choices,
                "benchmark": "mmlu",
            })
    return items


def format_benchmark_prompt(tokenizer, item, model_key, model_configs):
    """Format benchmark item for the model with chat template.

    Args:
        tokenizer: model tokenizer
        item: benchmark item dict
        model_key: key into model_configs
        model_configs: dict of model configurations
    """
    cfg = model_configs[model_key]
    messages = [{"role": "user", "content": item["prompt"]}]
    kwargs = {"tokenize": False, "add_generation_prompt": True}

    if cfg.get("native_tools"):
        try:
            formatted = tokenizer.apply_chat_template(
                messages, enable_thinking=False, **kwargs,
            )
        except TypeError:
            formatted = tokenizer.apply_chat_template(messages, **kwargs)
    else:
        try:
            formatted = tokenizer.apply_chat_template(messages, **kwargs)
        except Exception:
            formatted = f"User: {item['prompt']}\nAssistant:"

    # BOS handling
    bos = getattr(tokenizer, "bos_token", None)
    if bos and formatted.startswith(bos):
        formatted = formatted[len(bos):]

    return formatted


def check_gsm8k_answer(generated_text, target):
    """Check if GSM8K answer is correct.

    Extracts the final number from the generated text and compares.
    GSM8K answers are always integers.
    """
    text = generated_text.strip()
    target_num = int(target)

    # Check for #### pattern first (model mimicking GSM8K format)
    match = re.search(r'####\s*(-?\d[\d,]*)', text)
    if match:
        extracted = int(match.group(1).replace(",", ""))
        return extracted == target_num

    # Check for "the answer is X" pattern
    match = re.search(r'(?:answer|result|total)\s*(?:is|=|:)\s*\$?\s*(-?\d[\d,]*)', text, re.I)
    if match:
        extracted = int(match.group(1).replace(",", ""))
        return extracted == target_num

    # Check for boxed answer (LaTeX)
    match = re.search(r'\\boxed\{(-?\d[\d,]*)\}', text)
    if match:
        extracted = int(match.group(1).replace(",", ""))
        return extracted == target_num

    # Fallback: last number in text
    nums = re.findall(r'-?\d[\d,]+', text)
    if nums:
        last_num = int(nums[-1].replace(",", ""))
        return last_num == target_num

    # Check for target as standalone token
    if str(target_num) in text.split():
        return True

    return False


def check_mmlu_answer(generated_text, target):
    """Check if MMLU answer matches the target letter (A/B/C/D)."""
    text = generated_text.strip().upper()

    # Direct letter match at start
    if text and text[0] in "ABCD":
        return text[0] == target.upper()

    # "The answer is X" pattern
    match = re.search(r'(?:answer|choice)\s*(?:is|:)\s*([A-D])', text, re.I)
    if match:
        return match.group(1).upper() == target.upper()

    # Any standalone letter
    match = re.search(r'\b([A-D])\b', text)
    if match:
        return match.group(1) == target.upper()

    return False
