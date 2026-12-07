import glob
import os
import random
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rag_utils as r
import trl_utils as u

OUT = os.environ.get("TRL_OUT", "/fs/nexus-scratch/kakhil/trl_outputs")
STAGE = os.environ.get("TRL_STAGE", "retrieve")
TAG = os.environ.get("TRL_TAG", "_v4")
REVISER = os.environ.get("TRL_REVISER", "Qwen/Qwen3-14B")
GATE = os.environ.get("TRL_GATE", "allenai/OLMo-2-1124-13B-Instruct")
LIMIT = int(os.environ.get("TRL_LIMIT", "0"))
K = int(os.environ.get("TRL_K", "4"))
SAMPLES = int(os.environ.get("TRL_SAMPLES", "0"))
REVISE_TOKENS = int(os.environ.get("TRL_REVISE_TOKENS", "900"))
CHUNK = 64
DIR = f"{OUT}/data{TAG}"
REV_COLS = ["example_id", "raw", "status", "edits", "revised", "changed"]
GATE_COLS = ["example_id", "gate_raw", "verdict"]
os.makedirs(DIR, exist_ok=True)

data = u.load_jsonl(f"{OUT}/sft_v3.jsonl")
if LIMIT:
    data = data.head(LIMIT)


def done_chunks(sub):
    return sorted(glob.glob(f"{DIR}/{sub}/chunk_*.jsonl"))


def load_chunks(sub, cols):
    parts = [u.load_jsonl(p) for p in done_chunks(sub)]
    if not parts:
        return pd.DataFrame(columns=cols)
    return pd.concat(parts, ignore_index=True)


def todo(sub, n):
    os.makedirs(f"{DIR}/{sub}", exist_ok=True)
    return [s for s in range(0, n, CHUNK)
            if not os.path.exists(f"{DIR}/{sub}/chunk_{s:05d}.jsonl")]


def counts(s):
    return ", ".join(f"{k} {v}" for k, v in
                     s.value_counts(dropna=False).items()) or "none"


def with_passages(df):
    return df.merge(u.load_jsonl(f"{DIR}/passages.jsonl"), on="example_id")


def rag_prompts(df):
    return [r.build_rag_messages(q, p)
            for q, p in zip(df["question"], df["passages"])]


def as_completion(texts):
    return [[{"role": "assistant", "content": t}] for t in texts]


if STAGE == "retrieve":
    import numpy as np

    chunks = pd.read_json(f"{OUT}/rag/chunks.jsonl", lines=True)
    emb = np.load(f"{OUT}/rag/embeddings.npy")
    retriever = r.Retriever(chunks, embeddings=emb)
    rows = []
    for _, x in data.iterrows():
        hits = retriever.search(r.retrieval_query(x["question"]), k=K)
        rows.append({"example_id": x["example_id"],
                     "passages": r.format_passages(hits),
                     "chunk_ids": hits["chunk_id"].tolist()})
    u.save_jsonl(pd.DataFrame(rows), f"{DIR}/passages.jsonl")
    print("retrieved", len(rows), flush=True)

elif STAGE == "revise":
    data = with_passages(data)
    jobs = todo("revised", len(data))
    if jobs:
        model, tok = u.load_judge(REVISER)
        print("reviser on", model.device, flush=True)
    for start in jobs:
        part = data.iloc[start:start + CHUNK]
        convs = [[{"role": "user", "content": r.REVISER_PROMPT.format(
            question=q, passages=p, draft=d)}]
            for q, p, d in zip(part["question"], part["passages"],
                               part["answer"])]
        outs = [o[0] for o in u.generate_chat(
            model, tok, convs, batch_size=16, max_new_tokens=REVISE_TOKENS,
            temperature=0.3, top_p=0.9, seed=start, enable_thinking=False)]
        parsed = [r.parse_revision(o, d, p) for o, d, p in
                  zip(outs, part["answer"], part["passages"])]
        out = pd.DataFrame(parsed)
        out.insert(0, "example_id", part["example_id"].values)
        out.insert(1, "raw", outs)
        u.save_jsonl(out[REV_COLS], f"{DIR}/revised/chunk_{start:05d}.jsonl")
        print("revised examples", start, "to", start + len(part) - 1,
              "of", len(data), "changed", int(out["changed"].sum()),
              flush=True)
    for line in r.revision_stats(load_chunks("revised", REV_COLS)):
        print(line, flush=True)

elif STAGE == "gate":
    data = with_passages(data)
    rev = load_chunks("revised", REV_COLS)
    data = data.merge(rev[["example_id", "changed", "revised"]],
                      on="example_id")
    data = data[data["changed"].astype(bool)].reset_index(drop=True)
    print("examples to gate (changed only)", len(data), flush=True)
    jobs = todo("gate", len(data))
    if jobs:
        model, tok = u.load_judge(GATE)
        print("gate on", model.device, flush=True)
    rng = random.Random(0)
    for start in jobs:
        part = data.iloc[start:start + CHUNK]
        flips = [rng.random() < 0.5 for _ in range(len(part))]
        prompts = []
        for (_, x), f in zip(part.iterrows(), flips):
            a, b = ((x["revised"], x["answer"]) if f
                    else (x["answer"], x["revised"]))
            prompts.append(r.GATE_PROMPT.format(
                question=x["question"], passages=x["passages"], a=a, b=b))
        convs = [[{"role": "user", "content": p}] for p in prompts]
        outs = [o[0] for o in u.generate_chat(
            model, tok, convs, batch_size=2, max_new_tokens=5,
            temperature=0.01, top_p=1.0, enable_thinking=False)]
        verdicts = []
        for o, f in zip(outs, flips):
            v = r.parse_gate(o)
            verdicts.append(None if v is None else "tie" if v == "TIE" else
                            "revised" if (v == "A") == f else "draft")
        u.save_jsonl(pd.DataFrame({"example_id": part["example_id"].values,
                                   "gate_raw": outs, "verdict": verdicts}),
                     f"{DIR}/gate/chunk_{start:05d}.jsonl")
        print("gated examples", start, "to", start + len(part) - 1,
              "of", len(data), flush=True)
    gate = load_chunks("gate", GATE_COLS)
    print("gated total", len(gate), "verdicts", counts(gate["verdict"]),
          flush=True)

elif STAGE == "assemble":
    data = with_passages(data)
    rev = load_chunks("revised", REV_COLS)
    gate = load_chunks("gate", GATE_COLS)
    data = data.merge(rev[REV_COLS], on="example_id", how="left")
    data = data.merge(gate[["example_id", "verdict"]], on="example_id",
                      how="left")
    data["changed"] = data["changed"].fillna(False).astype(bool)
    data["status"] = data["status"].fillna("missing")
    data["edits"] = data["edits"].map(
        lambda e: e if isinstance(e, list) else [])
    data["revised"] = data["revised"].where(data["changed"], data["answer"])
    data.loc[~data["changed"], "verdict"] = None
    accepted = data["changed"] & (data["verdict"] == "revised")
    data["target"] = data["revised"].where(accepted, data["answer"])
    sft = pd.DataFrame({"example_id": data["example_id"],
                        "prompt": rag_prompts(data),
                        "completion": as_completion(data["target"])})
    u.save_jsonl(sft, f"{OUT}/sft{TAG}.jsonl")
    pp = data[accepted]
    pairs = pd.DataFrame({"question_id": pp["example_id"],
                          "prompt": rag_prompts(pp),
                          "chosen": as_completion(pp["revised"]),
                          "rejected": as_completion(pp["answer"])})
    u.save_jsonl(pairs, f"{OUT}/pairs{TAG}.jsonl")
    for line in r.revision_stats(data):
        print(line, flush=True)
    print("gate verdicts on changed examples",
          counts(data.loc[data["changed"], "verdict"]), flush=True)
    print("accepted revisions", int(accepted.sum()), flush=True)
    print("sft", len(sft), "fact pairs", len(pairs), flush=True)
    print("words draft", int(data["answer"].map(u.word_count).median()),
          "words target", int(data["target"].map(u.word_count).median()),
          flush=True)
    order = (data["changed"].astype(int) * 2
             + (data["edits"].map(len) > 0).astype(int))
    sample = data.loc[order.sort_values(ascending=False, kind="stable").index]
    if SAMPLES:
        sample = sample.head(SAMPLES)
    with open(f"{DIR}/samples.txt", "w") as f:
        for _, x in sample.iterrows():
            f.write(r.format_sample(x) + "\n")
