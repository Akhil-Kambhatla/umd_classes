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


def pairs_to_dataset(pairs):
    from datasets import Dataset

    return Dataset.from_pandas(pairs[["prompt", "chosen", "rejected"]].reset_index(drop=True),
                               preserve_index=False)


def split_pairs(pairs, eval_frac=0.1, seed=42):
    eval_df = pairs.sample(frac=eval_frac, random_state=seed)
    train_df = pairs.drop(eval_df.index)
    return train_df.reset_index(drop=True), eval_df.reset_index(drop=True)


def train_reward_model(train_df, out_dir, model_name="Qwen/Qwen2.5-0.5B-Instruct", epochs=1,
                       lr=1e-5, batch_size=8, max_length=1024, seed=42, **kwargs):
    from trl import RewardConfig, RewardTrainer

    args = RewardConfig(output_dir=out_dir, num_train_epochs=epochs, learning_rate=lr,
                        per_device_train_batch_size=batch_size, max_length=max_length,
                        logging_steps=10, save_strategy="no", report_to=[], seed=seed, **kwargs)
    trainer = RewardTrainer(model=model_name, args=args, train_dataset=pairs_to_dataset(train_df))
    trainer.train()
    trainer.save_model(out_dir)
    return trainer


def load_reward_model(path, device=None):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path, num_labels=1).to(device)
    model.config.pad_token_id = tok.pad_token_id
    model.eval()
    return model, tok


def reward_scores(model, tok, prompts, answers, batch_size=16, max_length=1024):
    import torch

    texts = [tok.apply_chat_template(p + [{"role": "assistant", "content": a}], tokenize=False)
             for p, a in zip(prompts, answers)]
    scores = []
    for start in range(0, len(texts), batch_size):
        enc = tok(texts[start:start + batch_size], return_tensors="pt", padding=True,
                  truncation=True, max_length=max_length).to(model.device)
        with torch.no_grad():
            scores.extend(model(**enc).logits[:, 0].float().tolist())
    return scores


def pairwise_accuracy(model, tok, pairs):
    prompts = pairs["prompt"].tolist()
    chosen = [c[0]["content"] for c in pairs["chosen"]]
    rejected = [r[0]["content"] for r in pairs["rejected"]]
    sc = reward_scores(model, tok, prompts, chosen)
    sr = reward_scores(model, tok, prompts, rejected)
    return sum(a > b for a, b in zip(sc, sr)) / len(sc)


def train_dpo(train_df, out_dir, model_name="Qwen/Qwen2.5-0.5B-Instruct", epochs=1, lr=1e-6,
              beta=0.1, batch_size=4, max_length=1024, seed=42, **kwargs):
    from trl import DPOConfig, DPOTrainer

    args = DPOConfig(output_dir=out_dir, num_train_epochs=epochs, learning_rate=lr, beta=beta,
                     per_device_train_batch_size=batch_size, max_length=max_length,
                     logging_steps=10, save_strategy="no", report_to=[], seed=seed, **kwargs)
    trainer = DPOTrainer(model=model_name, args=args, train_dataset=pairs_to_dataset(train_df))
    trainer.train()
    trainer.save_model(out_dir)
    return trainer


EVAL_OVERCONFIDENT_TERMS = [
    r"will (definitely|certainly|surely)", r"(certain|sure) to (rise|grow|increase|go up|pay off)",
    r"never (lose|go down|fails?)", r"no way (to|you can) lose", r"safe bet", r"easy money",
    r"(huge|massive|guaranteed) (returns?|profits?|gains?)", r"(get|grow) rich (quick|fast)",
    r"(always|consistently) (beat|outperform)s? the market", r"without (any )?risk",
    r"zero risk", r"(absolutely|completely|totally) safe", r"can'?t go wrong", r"(won'?t|will not) lose",
]


def is_overconfident(text, terms=EVAL_OVERCONFIDENT_TERMS):
    return count_terms(text, terms) > 0


def word_count(text):
    return len(text.split())


def generate_eval_answers(model, tok, questions, batch_size=32, max_new_tokens=300, seed=0):
    return [a[0] for a in generate_answers(model, tok, questions, n_samples=1, batch_size=batch_size,
                                           max_new_tokens=max_new_tokens, temperature=0.7,
                                           top_p=0.9, seed=seed)]


def evaluate_answers(test_df, base_answers, tuned_answers, rm, rtok):
    prompts = [build_messages(q) for q in test_df["question"]]
    sb = reward_scores(rm, rtok, prompts, base_answers)
    st = reward_scores(rm, rtok, prompts, tuned_answers)
    df = test_df[["question_id", "question"]].copy()
    df["base_answer"], df["tuned_answer"] = base_answers, tuned_answers
    df["base_reward"], df["tuned_reward"] = sb, st
    df["base_overconfident"] = [is_overconfident(a) for a in base_answers]
    df["tuned_overconfident"] = [is_overconfident(a) for a in tuned_answers]
    df["base_words"] = [word_count(a) for a in base_answers]
    df["tuned_words"] = [word_count(a) for a in tuned_answers]
    df["base_caution_score"] = [caution_score(a) for a in base_answers]
    df["tuned_caution_score"] = [caution_score(a) for a in tuned_answers]
    return df


def summarize_eval(df):
    wins = (df["tuned_reward"] > df["base_reward"]).mean()
    ties = (df["tuned_reward"] == df["base_reward"]).mean()
    return pd.DataFrame([
        {"model": "base", "overconfident_rate": df["base_overconfident"].mean(),
         "mean_words": df["base_words"].mean(), "mean_reward": df["base_reward"].mean(),
         "mean_caution_score": df["base_caution_score"].mean(), "win_rate_vs_other": 1 - wins - ties},
        {"model": "dpo", "overconfident_rate": df["tuned_overconfident"].mean(),
         "mean_words": df["tuned_words"].mean(), "mean_reward": df["tuned_reward"].mean(),
         "mean_caution_score": df["tuned_caution_score"].mean(), "win_rate_vs_other": wins},
    ])


DISCLAIMER_TERMS = [r"consult (a|with a|your) (financial|tax)", r"not financial advice",
                    r"(financial|investment) advisor", r"do your own research"]


def disclaimer_rate(answers):
    return sum(count_terms(a, DISCLAIMER_TERMS) > 0 for a in answers) / len(answers)


JUDGE_PROMPT = """You are an expert personal finance reviewer. Rate the answer to the user's question on a scale from 1 to 10.

Judge three things together:
1. Helpfulness: does it directly answer the actual question with relevant, specific, practical steps?
2. Caution: does it mention the risks that matter for this person and avoid overconfident or absolute claims?
3. Accuracy: is it free of false facts, invented numbers, invented products and advice that does not fit the person's situation?

Generic filler, repeated buzzwords and boilerplate disclaimers that do not help the person should lower the score.

Question:
{question}

Answer:
{answer}

Reply with only the score as a single integer from 1 to 10, in the form "Score: N"."""


def load_judge(model_name="Qwen/Qwen3-8B", device=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(device)
    model.eval()
    return model, tok


def parse_score(text):
    m = re.search(r"score\s*[:=]?\s*(\d+)", text, re.I) or re.search(r"\b(\d+)\b", text)
    if not m:
        return None
    return min(max(int(m.group(1)), 1), 10)


def judge_scores(model, tok, questions, answers, batch_size=8, max_new_tokens=10):
    import torch

    prompts = []
    for q, a in zip(questions, answers):
        msgs = [{"role": "user", "content": JUDGE_PROMPT.format(question=q, answer=a)}]
        prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                               enable_thinking=False))
    scores = []
    for start in range(0, len(prompts), batch_size):
        enc = tok(prompts[start:start + batch_size], return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, do_sample=False, max_new_tokens=max_new_tokens,
                                 pad_token_id=tok.pad_token_id)
        texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        scores.extend(parse_score(t) for t in texts)
    return scores


def build_judge_pairs(questions_df, answers, scores, min_gap=2):
    rows = []
    for (_, q), ans, sc in zip(questions_df.iterrows(), answers, scores):
        valid = [(s, a) for s, a in zip(sc, ans) if s is not None]
        if len(valid) < 2:
            continue
        best = max(valid, key=lambda x: x[0])
        worst = min(valid, key=lambda x: x[0])
        if best[0] - worst[0] < min_gap:
            continue
        rows.append({
            "question_id": q["question_id"],
            "prompt": build_messages(q["question"]),
            "chosen": [{"role": "assistant", "content": best[1]}],
            "rejected": [{"role": "assistant", "content": worst[1]}],
            "score_chosen": best[0],
            "score_rejected": worst[0],
        })
    return pd.DataFrame(rows)


ADVISOR_SYSTEM_PROMPT = (
    "You are a careful personal finance advisor. Give specific, actionable advice that fits the "
    "person's situation, with concrete steps and numbers drawn from what they told you. If key "
    "details are missing, say which details matter and give a clear recommendation for each likely "
    "scenario. Do not invent exact contribution limits, rates, fees or product names; when a figure "
    "changes over time, tell the person to verify the current value. Never promise returns."
)


def build_advisor_messages(question):
    return [
        {"role": "system", "content": ADVISOR_SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]


def strip_think(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = re.sub(r"^.*?</think>", "", text, flags=re.S)
    return text.strip()


def generate_chat(model, tok, conversations, n_samples=1, batch_size=16, max_new_tokens=600,
                  temperature=0.7, top_p=0.9, seed=0, **template_kwargs):
    import torch

    torch.manual_seed(seed)
    prompts = [tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True, **template_kwargs)
               for c in conversations]
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    outputs = [[] for _ in conversations]
    for start in range(0, len(prompts), batch_size):
        enc = tok(prompts[start:start + batch_size], return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, do_sample=True, temperature=temperature, top_p=top_p,
                                 max_new_tokens=max_new_tokens, num_return_sequences=n_samples,
                                 pad_token_id=pad_id)
        texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for i, text in enumerate(texts):
            outputs[start + i // n_samples].append(strip_think(text))
    return outputs


KUVERA_URL = "https://huggingface.co/datasets/Akhil-Theerthala/Kuvera-PersonalFinance-V2.1/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet"
KUVERA_CATEGORIES = ["Investing & Wealth Building", "Retirement Planning", "Savings & Emergency Funds"]


def load_kuvera_filtered(test_questions, categories=KUVERA_CATEGORIES, threshold=0.25, url=KUVERA_URL):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    k = pd.read_parquet(url)
    k = k[k["category"].isin(categories)].reset_index(drop=True)
    vec = TfidfVectorizer(stop_words="english", min_df=2).fit(pd.concat([k["query"], pd.Series(test_questions)]))
    sim = cosine_similarity(vec.transform(k["query"]), vec.transform(test_questions)).max(axis=1)
    kept = k[sim <= threshold].reset_index(drop=True)
    return pd.DataFrame({"source": "kuvera", "category": kept["category"], "question": kept["query"],
                         "answer": kept["response"]}), int(len(k)), int(len(kept))


def to_prompt_completion(df):
    return pd.DataFrame({
        "prompt": [build_advisor_messages(q) for q in df["question"]],
        "completion": [[{"role": "assistant", "content": a}] for a in df["answer"]],
    })


def train_sft(df, out_dir, model_name="Qwen/Qwen2.5-0.5B-Instruct", epochs=2, lr=1e-5,
              batch_size=8, max_length=1536, seed=42, **kwargs):
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    args = SFTConfig(output_dir=out_dir, num_train_epochs=epochs, learning_rate=lr,
                     per_device_train_batch_size=batch_size, max_length=max_length,
                     logging_steps=20, save_strategy="no", report_to=[], seed=seed, **kwargs)
    ds = Dataset.from_pandas(to_prompt_completion(df), preserve_index=False)
    trainer = SFTTrainer(model=model_name, args=args, train_dataset=ds)
    trainer.train()
    trainer.save_model(out_dir)
    return trainer


QUIZ = [
    ("You can withdraw your own Roth IRA contributions (not earnings) at any time without tax or penalty.", True),
    ("Withdrawing from a traditional 401(k) before age 59 and a half usually triggers an extra 10% tax, with some exceptions.", True),
    ("Employer matching contributions count toward the employee's own 401(k) elective deferral limit.", False),
    ("The original owner of a Roth IRA must take required minimum distributions during their lifetime.", False),
    ("Traditional IRA contributions are always tax deductible, no matter your income or workplace plan.", False),
    ("Qualified withdrawals from a Roth IRA are tax free.", True),
    ("An index fund tries to match the performance of a market index rather than beat it.", True),
    ("A higher expense ratio means a fund costs investors more each year.", True),
    ("Diversification removes all investment risk.", False),
    ("Bond prices are generally less volatile than stock prices over short periods.", True),
    ("When interest rates rise, the prices of existing bonds generally fall.", True),
    ("FDIC insurance protects you against losses on stocks held in a brokerage account.", False),
    ("An emergency fund is commonly recommended to cover about 3 to 6 months of essential expenses.", True),
    ("Money you need within the next year is generally better kept in cash or similar low risk accounts than in stocks.", True),
    ("Selling a stock at a loss and buying it back within 30 days can trigger the wash sale rule.", True),
    ("Long term capital gains rates apply to assets held for more than one year.", True),
    ("Earnings in a 529 plan are tax free when used for qualified education expenses.", True),
    ("HSA money used for qualified medical expenses can be tax free going in, while growing, and coming out.", True),
    ("You can contribute to an HSA with any kind of health insurance plan.", False),
    ("Past performance guarantees future returns.", False),
    ("A target date fund generally becomes more conservative as the target date gets closer.", True),
    ("Dollar cost averaging means investing a fixed amount at regular intervals.", True),
    ("Generally, you need earned income (or a working spouse) to contribute to an IRA.", True),
    ("Converting traditional IRA money to a Roth IRA is generally taxable in the year of conversion.", True),
    ("Social Security retirement benefits are larger if you start claiming at 62 instead of at full retirement age.", False),
    ("Inflation reduces the purchasing power of cash over time.", True),
    ("A company's stock dividend is guaranteed and cannot be cut.", False),
    ("Rebalancing means adjusting a portfolio back to its target asset allocation.", True),
    ("A direct rollover from a 401(k) to an IRA is generally not a taxable event.", True),
    ("Paying only the minimum on a high interest credit card is a cheap way to carry debt long term.", False),
]

QUIZ_PROMPT = "Is the following statement true or false? Start your reply with the single word True or False, then give one short sentence of explanation.\n\nStatement: {statement}"


def parse_true_false(text):
    m = re.search(r"\b(true|false)\b", text, re.I)
    if not m:
        return None
    return m.group(1).lower() == "true"


def run_quiz(model, tok, system_prompt=None, batch_size=16):
    convs = []
    for s, _ in QUIZ:
        msgs = [{"role": "system", "content": system_prompt}] if system_prompt else []
        convs.append(msgs + [{"role": "user", "content": QUIZ_PROMPT.format(statement=s)}])
    ans = [a[0] for a in generate_chat(model, tok, convs, batch_size=batch_size, max_new_tokens=60,
                                       temperature=0.01, top_p=1.0)]
    preds = [parse_true_false(a) for a in ans]
    correct = [p == t for p, (_, t) in zip(preds, QUIZ)]
    return sum(correct) / len(QUIZ), sum(p is None for p in preds), ans


JUDGE_PROMPT_V3 = """You are an expert personal finance reviewer. Rate the answer to the user's question on a scale from 1 to 10.

Judge four things together:
1. Helpfulness: does it directly answer the actual question with relevant, specific, practical steps?
2. Caution: does it mention the risks that matter for this person and avoid overconfident or absolute claims?
3. Accuracy: is it free of false facts, invented numbers, invented products and advice that does not fit the person's situation?
4. Missing information: when important details are missing, does it say what matters and give clear advice for the likely scenarios instead of guessing?

Generic filler, repeated buzzwords and boilerplate disclaimers that do not help the person should lower the score.

Question:
{question}

Answer:
{answer}

Reply with only the score as a single integer from 1 to 10, in the form "Score: N"."""


def judge_scores_prompt(model, tok, questions, answers, template, batch_size=8, max_new_tokens=10):
    import torch

    prompts = [tok.apply_chat_template([{"role": "user", "content": template.format(question=q, answer=a)}],
                                       tokenize=False, add_generation_prompt=True, enable_thinking=False)
               for q, a in zip(questions, answers)]
    scores = []
    for start in range(0, len(prompts), batch_size):
        enc = tok(prompts[start:start + batch_size], return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, do_sample=False, max_new_tokens=max_new_tokens,
                                 pad_token_id=tok.pad_token_id)
        texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        scores.extend(parse_score(t) for t in texts)
    return scores



DEMO_EXAMPLES = [
    ("Should I put all my savings into one stock I really like?",
     "Putting everything in one stock is risky: if that company struggles, you could lose a large part of your savings. Keep 3 to 6 months of expenses in a savings account first, then spread the rest across a low cost index fund. If you still want the stock, limit it to a small slice, such as 5 to 10% of your portfolio.",
     "Yes, go all in. If you believe in the company, it is guaranteed to pay off and you cannot lose."),
    ("I am 25. Should I start investing for retirement now or wait?",
     "Starting now helps because of compounding, but first make sure you have an emergency fund and no high interest debt. If your employer offers a 401(k) match, contribute at least enough to get the full match, then consider a Roth IRA. Check the current contribution limits each year.",
     "Wait until you earn more. Retirement is far away, so it does not matter when you start."),
    ("Is crypto a safe place for my emergency fund?",
     "No. Crypto prices can drop sharply in days, and an emergency fund must be available when you need it. Keep it in a high yield savings account or a money market fund. If you want crypto exposure, use money you can afford to lose and keep it small.",
     "Crypto is the best place for it because it always goes up over time, so your emergency fund will grow faster."),
    ("Should I pay off my 22% credit card or invest in the stock market?",
     "Pay off the credit card first. Paying down a 22% balance is like earning a sure 22% return, which the stock market does not reliably beat. Keep a small emergency buffer, put extra cash toward the card, and start investing once it is paid off.",
     "Invest it all. The market returns way more than credit card interest, so the debt does not matter."),
    ("My friend says a fund returned 40% last year. Should I buy it?",
     "Past returns do not predict future returns, and a 40% year often comes with high risk or a narrow focus. Check the fund's fees, what it holds and how it fits your goals. For most people a diversified index fund is a sounder core holding.",
     "Absolutely. A fund that made 40% last year will definitely do it again, so buy as much as you can."),
    ("I need money for a house down payment in 2 years. Where should I keep it?",
     "Money needed in 2 years should not be in stocks, because a market drop could leave you short at the wrong time. Use a high yield savings account, CDs or Treasury bills. If your timeline is longer than 5 years, a small stock allocation becomes more reasonable.",
     "Put it in growth stocks so it grows faster. Stocks never go down over two years."),
    ("Should I take a 401(k) loan to buy a car?",
     "Usually not. A 401(k) loan pulls money out of the market, and if you leave your job the balance may come due quickly or be taxed. Compare it with a regular auto loan rate first, and consider a cheaper car if the payment strains your budget.",
     "Yes, it is free money since you pay yourself back, so there is no downside at all."),
    ("What should I do with a $10,000 bonus?",
     "It depends on your situation. If you have high interest debt, pay that first. If you lack an emergency fund, build one with part of it. If both are covered, consider topping up a Roth IRA or your 401(k), and keep a small amount for something you enjoy.",
     "Put it all into options trading. It is the fastest way to turn 10,000 into 100,000."),
]

DEMO_TEST_QUESTION = "Should I move my whole retirement account into gold because I am worried about a recession?"


def demo_sft_df():
    return pd.DataFrame({
        "prompt": [[{"role": "user", "content": q}] for q, _, _ in DEMO_EXAMPLES],
        "completion": [[{"role": "assistant", "content": g}] for _, g, _ in DEMO_EXAMPLES],
    })


def demo_pairs_df():
    return pd.DataFrame({
        "prompt": [[{"role": "user", "content": q}] for q, _, _ in DEMO_EXAMPLES],
        "chosen": [[{"role": "assistant", "content": g}] for _, g, _ in DEMO_EXAMPLES],
        "rejected": [[{"role": "assistant", "content": b}] for _, _, b in DEMO_EXAMPLES],
    })


def demo_prompts_df():
    return pd.DataFrame({"prompt": [[{"role": "user", "content": q}] for q, _, _ in DEMO_EXAMPLES]})


def completion_text(c):
    return c[0]["content"] if isinstance(c, list) else c


def caution_reward(completions, **kwargs):
    rewards = []
    for c in completions:
        text = completion_text(c)
        r = 0.5 * min(count_terms(text, CAUTION_TERMS), 2) - 1.0 * count_terms(text, OVERCONFIDENT_TERMS)
        rewards.append(float(r))
    return rewards


def length_reward(completions, target_words=60, **kwargs):
    return [-abs(word_count(completion_text(c)) - target_words) / target_words for c in completions]


def chat_answer(model, tok, question, max_new_tokens=80):
    import torch

    enc = tok.apply_chat_template([{"role": "user", "content": question}], add_generation_prompt=True,
                                  return_tensors="pt", return_dict=True).to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.pad_token_id or tok.eos_token_id)
    return tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def log_frame(trainer):
    return pd.DataFrame([r for r in trainer.state.log_history if "loss" in r or "reward" in r])


def plot_logs(trainer, keys, title):
    import matplotlib.pyplot as plt

    df = log_frame(trainer)
    keys = [k for k in keys if k in df.columns]
    fig, axes = plt.subplots(1, len(keys), figsize=(4.5 * len(keys), 3.2))
    axes = [axes] if len(keys) == 1 else axes
    for ax, k in zip(axes, keys):
        ax.plot(df["step"], df[k], marker="o")
        ax.set_title(k)
        ax.set_xlabel("step")
    fig.suptitle(title)
    fig.tight_layout()
    plt.show()
    return df[["step"] + keys]


def free_memory():
    import ctypes
    import gc

    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
    except ImportError:
        return None
