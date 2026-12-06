import glob
import os
import random
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rag_utils as r
import torch
import trl_utils as u

OUT = os.environ.get("TRL_OUT", "/fs/nexus-scratch/kakhil/trl_outputs")
STAGE = os.environ.get("TRL_STAGE", "retrieve")
TAG = os.environ.get("TRL_TAG", "_v4")
REVISER = os.environ.get("TRL_REVISER", "Qwen/Qwen3-32B")
GATE = os.environ.get("TRL_GATE", "allenai/OLMo-2-1124-13B-Instruct")
LIMIT = int(os.environ.get("TRL_LIMIT", "0"))
K = int(os.environ.get("TRL_K", "4"))
CHUNK = 64
DIR = f"{OUT}/data{TAG}"
os.makedirs(DIR, exist_ok=True)

data = u.load_jsonl(f"{OUT}/sft_v3.jsonl")
if LIMIT:
    data = data.head(LIMIT)


def done_chunks(sub):
    return sorted(glob.glob(f"{DIR}/{sub}/chunk_*.jsonl"))


def todo(sub, n):
    os.makedirs(f"{DIR}/{sub}", exist_ok=True)
    return [s for s in range(0, n, CHUNK) if not os.path.exists(f"{DIR}/{sub}/chunk_{s:05d}.jsonl")]


if STAGE == "retrieve":
    chunks = pd.read_json(f"{OUT}/rag/chunks.jsonl", lines=True)
    import numpy as np

    emb = np.load(f"{OUT}/rag/embeddings.npy")
    retriever = r.Retriever(chunks, embeddings=emb)
    rows = []
    for _, x in data.iterrows():
        hits = retriever.search(r.retrieval_query(x["question"]), k=K)
        rows.append({"example_id": x["example_id"], "passages": r.format_passages(hits),
                     "chunk_ids": hits["chunk_id"].tolist()})
    u.save_jsonl(pd.DataFrame(rows), f"{DIR}/passages.jsonl")
    print("retrieved", len(rows), flush=True)

elif STAGE == "revise":
    data = data.merge(u.load_jsonl(f"{DIR}/passages.jsonl"), on="example_id")
    jobs = todo("revised", len(data))
    if jobs:
        model, tok = u.load_judge(REVISER)
        print("reviser on", model.device, flush=True)
        for start in jobs:
            part = data.iloc[start:start + CHUNK]
            convs = [[{"role": "user", "content": r.REVISER_PROMPT.format(question=q, passages=p, draft=d)}]
                     for q, p, d in zip(part["question"], part["passages"], part["answer"])]
            outs = [o[0] for o in u.generate_chat(model, tok, convs, batch_size=16, max_new_tokens=900,
                                                  temperature=0.3, top_p=0.9, seed=start, enable_thinking=False)]
            parsed = [r.parse_revision(o) for o in outs]
            u.save_jsonl(pd.DataFrame({"example_id": part["example_id"].values, "raw": outs,
                                       "errors": [p[0] for p in parsed], "revised": [p[1] for p in parsed]}),
                         f"{DIR}/revised/chunk_{start:05d}.jsonl")
            print("revised", start, flush=True)

elif STAGE == "gate":
    data = data.merge(u.load_jsonl(f"{DIR}/passages.jsonl"), on="example_id")
    rev = pd.concat([u.load_jsonl(p) for p in done_chunks("revised")])
    data = data.merge(rev[["example_id", "errors", "revised"]], on="example_id")
    data = data[data["revised"].notna()].reset_index(drop=True)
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
                a, b = (x["revised"], x["answer"]) if f else (x["answer"], x["revised"])
                prompts.append(r.GATE_PROMPT.format(question=x["question"], passages=x["passages"], a=a, b=b))
            convs = [[{"role": "user", "content": p}] for p in prompts]
            outs = [o[0] for o in u.generate_chat(model, tok, convs, batch_size=8, max_new_tokens=5,
                                                  temperature=0.01, top_p=1.0, enable_thinking=False)]
            verdicts = []
            for o, f in zip(outs, flips):
                v = r.parse_gate(o)
                verdicts.append(None if v is None else "tie" if v == "TIE" else
                                "revised" if (v == "A") == f else "draft")
            u.save_jsonl(pd.DataFrame({"example_id": part["example_id"].values, "gate_raw": outs, "verdict": verdicts}),
                         f"{DIR}/gate/chunk_{start:05d}.jsonl")
            print("gated", start, flush=True)

elif STAGE == "assemble":
    data = data.merge(u.load_jsonl(f"{DIR}/passages.jsonl"), on="example_id")
    rev = pd.concat([u.load_jsonl(p) for p in done_chunks("revised")])
    gate = pd.concat([u.load_jsonl(p) for p in done_chunks("gate")])
    data = data.merge(rev[["example_id", "errors", "revised"]], on="example_id", how="left")
    data = data.merge(gate[["example_id", "verdict"]], on="example_id", how="left")
    data["n_errors"] = data["errors"].map(lambda e: len(e) if isinstance(e, list) else 0)
    accepted = data["verdict"] == "revised"
    data["target"] = data["revised"].where(accepted, data["answer"])
    sft = pd.DataFrame({
        "example_id": data["example_id"],
        "prompt": [r.build_rag_messages(q, p) for q, p in zip(data["question"], data["passages"])],
        "completion": [[{"role": "assistant", "content": t}] for t in data["target"]],
    })
    u.save_jsonl(sft, f"{OUT}/sft{TAG}.jsonl")
    pp = data[accepted & (data["n_errors"] > 0)]
    pairs = pd.DataFrame({
        "question_id": pp["example_id"],
        "prompt": [r.build_rag_messages(q, p) for q, p in zip(pp["question"], pp["passages"])],
        "chosen": [[{"role": "assistant", "content": t}] for t in pp["revised"]],
        "rejected": [[{"role": "assistant", "content": t}] for t in pp["answer"]],
    })
    u.save_jsonl(pairs, f"{OUT}/pairs{TAG}.jsonl")
    print("examples", len(data), "revised parsed", int(data["revised"].notna().sum()), flush=True)
    print(data["verdict"].value_counts(dropna=False).to_string(), flush=True)
    print("drafts with errors found", int((data["n_errors"] > 0).sum()), "mean errors", round(data["n_errors"].mean(), 2), flush=True)
    print("sft", len(sft), "fact pairs", len(pairs), flush=True)
    print("words draft", int(data["answer"].map(u.word_count).median()),
          "words target", int(data["target"].map(u.word_count).median()), flush=True)
    sample = data[accepted & (data["n_errors"] > 0)].head(5)
    with open(f"{DIR}/samples.txt", "w") as f:
        for _, x in sample.iterrows():
            f.write("=" * 80 + "\nQ: " + x["question"][:400] + "\n\nERRORS:\n- " + "\n- ".join(x["errors"]) +
                    "\n\nDRAFT:\n" + x["answer"][:1500] + "\n\nREVISED:\n" + x["revised"][:1500] + "\n\n")
