import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import trl_utils as u

OUT = os.environ.get("TRL_OUT", "/fs/nexus-scratch/kakhil/trl_outputs")

pairs = u.load_jsonl(f"{OUT}/pairs.jsonl")
train_pairs, eval_pairs = u.split_pairs(pairs)
u.save_jsonl(train_pairs, f"{OUT}/pairs_train.jsonl")
u.save_jsonl(eval_pairs, f"{OUT}/pairs_eval.jsonl")
print("pairs train", len(train_pairs), "eval", len(eval_pairs), flush=True)

if not os.path.exists(f"{OUT}/reward_model/config.json"):
    u.train_reward_model(train_pairs, f"{OUT}/reward_model", bf16=True, gradient_checkpointing=True)
    torch.cuda.empty_cache()
rm, rtok = u.load_reward_model(f"{OUT}/reward_model")
acc = u.pairwise_accuracy(rm, rtok, eval_pairs)
metrics = {"pairwise_accuracy": acc, "n_train_pairs": len(train_pairs), "n_eval_pairs": len(eval_pairs)}
with open(f"{OUT}/reward_metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)
print(metrics, flush=True)
del rm
torch.cuda.empty_cache()

if not os.path.exists(f"{OUT}/dpo_model/config.json"):
    u.train_dpo(train_pairs, f"{OUT}/dpo_model", lr=2e-6, bf16=True, gradient_checkpointing=True)
print("done", flush=True)
