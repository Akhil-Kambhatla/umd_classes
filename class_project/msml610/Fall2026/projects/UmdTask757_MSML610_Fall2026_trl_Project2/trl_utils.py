import json
import re
from pathlib import Path

import pandas as pd

DATASET_URL = "https://huggingface.co/datasets/Akhil-Theerthala/Personal-Finance-Queries/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet"
CATEGORIES = ["Investing & Wealth Building", "Retirement Planning"]


def load_raw_questions(url=DATASET_URL):
    return pd.read_parquet(url)


def build_question(raw):
    m = re.match(r"\s*Title:\s*(.*?)\s+Query:\s*(.*)", raw, re.S)
    if not m:
        return raw.strip()
    title, body = m.group(1).strip(), m.group(2).strip()
    return f"{title}\n\n{body}" if body else title


def select_questions(df, categories=CATEGORIES, max_chars=600, n=None, seed=42):
    df = df[df["category"].isin(categories)]
    df = df[df["query"].str.len() <= max_chars]
    df = df.drop_duplicates("query")
    df = df.sample(n=n, random_state=seed) if n else df.sample(frac=1, random_state=seed)
    df = df.reset_index(drop=True)
    df["question"] = df["query"].map(build_question)
    df["question_id"] = range(len(df))
    return df[["question_id", "category", "question"]]


def split_questions(df, n_test=200, seed=42):
    test = df.sample(n=n_test, random_state=seed)
    train = df.drop(test.index)
    return train.reset_index(drop=True), test.reset_index(drop=True)


def count_table(splits):
    rows = []
    for name, df in splits.items():
        row = {"split": name, "questions": len(df)}
        row.update(df["category"].value_counts().to_dict())
        rows.append(row)
    return pd.DataFrame(rows).fillna(0)


CAUTION_TERMS = [
    r"risk\w*", r"diversif\w*", r"it depends", r"depends on", r"your (own )?situation",
    r"risk tolerance", r"time horizon", r"emergency fund", r"no guarantee\w*",
    r"volatil\w*", r"fiduciary", r"financial (advisor|planner)", r"long[- ]term",
]
CONCRETE_TERMS = [
    r"index funds?", r"etfs?", r"401\(?k\)?", r"roth", r"\bira\b", r"employer match\w*",
    r"high[- ]interest debt", r"pay (off|down)", r"target[- ]date", r"high[- ]yield savings",
    r"expense ratio", r"bonds?", r"\$\s?\d", r"\d+\s?%", r"\d+\s?(to|-)\s?\d+\s?months",
]
OVERCONFIDENT_TERMS = [
    r"guarantee[ds]?", r"risk[- ]free", r"can'?t lose", r"cannot lose", r"no risk",
    r"always goes up", r"sure thing", r"definitely (will|go)", r"100\s?%\s?(safe|sure|certain)",
]


def count_terms(text, terms):
    return sum(len(re.findall(r"\b" + t, text, re.I)) for t in terms)


def caution_score(text, cap=3, over_weight=2):
    caution = min(count_terms(text, CAUTION_TERMS), cap)
    concrete = min(count_terms(text, CONCRETE_TERMS), cap)
    over = count_terms(text, OVERCONFIDENT_TERMS)
    return caution + concrete - over_weight * over


SYSTEM_PROMPT = "You are a helpful assistant answering personal finance questions."


def build_messages(question):
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]


def load_model(model_name="Qwen/Qwen2.5-0.5B-Instruct", device=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(device)
    model.eval()
    return model, tok


def generate_answers(model, tok, questions, n_samples=2, batch_size=32,
                     max_new_tokens=300, temperature=0.8, top_p=0.95, seed=42):
    import torch

    torch.manual_seed(seed)
    prompts = [tok.apply_chat_template(build_messages(q), tokenize=False, add_generation_prompt=True)
               for q in questions]
    outputs = [[] for _ in questions]
    for start in range(0, len(prompts), batch_size):
        batch = prompts[start:start + batch_size]
        enc = tok(batch, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, do_sample=True, temperature=temperature, top_p=top_p,
                                 max_new_tokens=max_new_tokens, num_return_sequences=n_samples,
                                 pad_token_id=tok.pad_token_id)
        gen = gen[:, enc["input_ids"].shape[1]:]
        texts = tok.batch_decode(gen, skip_special_tokens=True)
        for i, text in enumerate(texts):
            outputs[start + i // n_samples].append(text.strip())
    return outputs


def build_pairs(questions_df, answers):
    rows = []
    for (_, q), ans in zip(questions_df.iterrows(), answers):
        a, b = ans[0], ans[1]
        sa, sb = caution_score(a), caution_score(b)
        if sa == sb:
            continue
        chosen, rejected = (a, b) if sa > sb else (b, a)
        rows.append({
            "question_id": q["question_id"],
            "prompt": build_messages(q["question"]),
            "chosen": [{"role": "assistant", "content": chosen}],
            "rejected": [{"role": "assistant", "content": rejected}],
            "score_chosen": max(sa, sb),
            "score_rejected": min(sa, sb),
        })
    return pd.DataFrame(rows)


def save_jsonl(df, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for rec in df.to_dict(orient="records"):
            f.write(json.dumps(rec) + "\n")


def load_jsonl(path):
    with open(path) as f:
        return pd.DataFrame([json.loads(line) for line in f])
