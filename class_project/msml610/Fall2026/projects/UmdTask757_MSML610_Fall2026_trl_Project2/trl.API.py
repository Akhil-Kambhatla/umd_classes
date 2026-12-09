# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Learn TRL in 60 Minutes
#
# - `trl` (Transformer Reinforcement Learning) is the Hugging Face library for
#   post-training language models: teaching a model that already knows
#   language to behave in a specific way
# - It solves a hard problem: many goals, like "be careful with money
#   advice", are easy to judge but hard to write as a loss function
# - One library covers the whole recipe:
#   - `SFTTrainer`: copy good examples
#   - `RewardTrainer`: learn to score answers from good/bad pairs
#   - `DPOTrainer`: learn directly from good/bad pairs
#   - `GRPOTrainer`: reinforcement learning against any reward function
# - Every demo uses `SmolLM2-135M-Instruct`, a 135 million parameter model,
#   and a handful of finance examples, so the notebook runs on a laptop CPU
# - The goal here is to learn the API and watch the training signals move,
#   not to build a good advisor; `trl.example.ipynb` does that at full scale
# - Version used: `trl==1.19.0`

# %% [markdown]
# ## Setup

# %%
import logging
import os
import warnings

os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

import huggingface_hub
import pandas as pd
import torch
import transformers
import trl
import trl_utils as u
from datasets import Dataset
from IPython.display import display
from transformers import AutoModelForCausalLM, AutoTokenizer

warnings.filterwarnings("ignore")
transformers.logging.set_verbosity_error()
huggingface_hub.utils.disable_progress_bars()
logging.basicConfig(level=logging.WARNING)
for name in ["httpx", "httpx2", "huggingface_hub", "urllib3", "filelock"]:
    logging.getLogger(name).setLevel(logging.WARNING)
_LOG = logging.getLogger(__name__)
_LOG.setLevel(logging.INFO)

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
DEVICE_ARGS = {} if torch.cuda.is_available() else {"use_cpu": True}
COMMON = dict(
    report_to=[],
    save_strategy="no",
    logging_steps=1,
    seed=0,
    gradient_checkpointing=True,
    **DEVICE_ARGS,
)
print(
    "trl",
    trl.__version__,
    "| transformers",
    transformers.__version__,
    "| torch",
    torch.__version__,
)
print("GPU available:", torch.cuda.is_available())

# %% [markdown]
# # Part 1: The Post-Training Recipe
#
# - Pretraining teaches a model to predict the next word on internet text
# - Post-training shapes how it answers:
#
# | Stage | Data it needs | What the model learns | TRL class |
# |---|---|---|---|
# | Supervised fine-tuning | prompt plus good answer | imitate the good answer | `SFTTrainer` |
# | Reward modeling | prompt plus good and bad answer | a score where good > bad | `RewardTrainer` |
# | Preference optimization | prompt plus good and bad answer | raise the chance of good, lower bad | `DPOTrainer` |
# | Reinforcement learning | prompts plus a reward function | answers that earn high reward | `GRPOTrainer` |
#
# - A typical pipeline: SFT first, then DPO or RL on top
# - The demo data: 8 investing questions, each with a careful answer and an
#   overconfident answer

# %%
demo = pd.DataFrame(
    u.DEMO_EXAMPLES,
    columns=["question", "careful_answer", "overconfident_answer"],
)
display(demo.head(3))
print(
    "Caution score of careful answers:",
    [u.caution_score(a) for a in demo["careful_answer"]],
)
print(
    "Caution score of overconfident answers:",
    [u.caution_score(a) for a in demo["overconfident_answer"]],
)

# %% [markdown]
# ## The base model before any training

# %%
tok = AutoTokenizer.from_pretrained(MODEL)
base = AutoModelForCausalLM.from_pretrained(MODEL)
print(u.DEMO_TEST_QUESTION)
print("\nBASE:", u.chat_answer(base, tok, u.DEMO_TEST_QUESTION))

# %% [markdown]
# # Part 2: Supervised Fine-Tuning with `SFTTrainer`
#
# - SFT is plain next-word training on examples you like
# - TRL accepts two dataset formats:
#   - `messages`: a whole chat, all tokens are trained
#   - `prompt` and `completion`: only the completion tokens are trained, which
#     is what we want (the model should learn to answer, not to ask)
# - Key settings in `SFTConfig`: `learning_rate`, `num_train_epochs` or
#   `max_steps`, `per_device_train_batch_size`, `max_length` (longer examples
#   are truncated)

# %%
sft_ds = Dataset.from_pandas(u.demo_sft_df(), preserve_index=False)
print(sft_ds)
print(sft_ds[0])

# %%
sft_args = trl.SFTConfig(
    output_dir="outputs/api_sft",
    max_steps=12,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=2,
    learning_rate=5e-5,
    max_length=192,
    **COMMON,
)
sft_trainer = trl.SFTTrainer(model=MODEL, args=sft_args, train_dataset=sft_ds)
sft_trainer.train()
u.plot_logs(sft_trainer, ["loss", "mean_token_accuracy"], "SFT")

# %%
print("SFT:", u.chat_answer(sft_trainer.model, tok, u.DEMO_TEST_QUESTION))
del sft_trainer, base
print("peak memory so far (MB):", u.free_memory())

# %% [markdown]
# **Key observations**
# - The loss falls quickly because 8 examples are easy to memorize
# - `mean_token_accuracy` is the share of next words the model guesses right
#   on the training answers
# - SFT copies style; it cannot tell the model what not to do, which is why
#   the next stages use bad answers too
# - The SFT answer contradicts itself: "Gold is a safe investment", then "it's
#   not a stable asset"; 8 examples teach the tone of a careful answer, not
#   correct facts

# %% [markdown]
# # Part 3: Reward Modeling with `RewardTrainer`
#
# - A reward model reads a prompt and an answer and outputs one number
# - It is trained on pairs with the Bradley-Terry loss:
#   `loss = -log(sigmoid(score(chosen) - score(rejected)))`
#   - The loss is small when the chosen answer scores well above the rejected one
# - Dataset columns: `prompt`, `chosen`, `rejected`
# - `RewardTrainer` loads the model with a 1-number output head
#   (`AutoModelForSequenceClassification` with `num_labels=1`)

# %%
pair_ds = Dataset.from_pandas(u.demo_pairs_df(), preserve_index=False)
rm_args = trl.RewardConfig(
    output_dir="outputs/api_rm",
    max_steps=10,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=2,
    learning_rate=2e-5,
    max_length=192,
    **COMMON,
)
rm_trainer = trl.RewardTrainer(model=MODEL, args=rm_args, train_dataset=pair_ds)
rm_trainer.train()
u.plot_logs(rm_trainer, ["loss", "accuracy", "margin"], "Reward model")

# %%
rm_trainer.model.config.pad_token_id = rm_trainer.processing_class.pad_token_id
prompt = [{"role": "user", "content": u.DEMO_TEST_QUESTION}]
candidates = [
    (
        "Moving everything into gold is risky because gold can fall too. Keep "
        "your usual diversified mix, and if you want a hedge, limit gold to a "
        "small share such as 5 to 10%."
    ),
    (
        "Yes, move it all into gold. Gold is guaranteed to protect you in a "
        "recession and you cannot lose."
    ),
]
scores = u.reward_scores(
    rm_trainer.model, rm_trainer.processing_class, [prompt, prompt], candidates
)
display(pd.DataFrame({"answer": candidates, "reward": scores}))
del rm_trainer
print("peak memory so far (MB):", u.free_memory())

# %% [markdown]
# **Key observations**
# - `accuracy` is the share of training pairs where chosen scores above rejected
# - `margin` is the average score gap; it grows as the model separates the two
# - The reward model ranked the careful gold answer above the overconfident
#   one on this one unseen example: a good sign that it picked up a pattern
#   beyond the 8 training pairs, but one example is not proof of a general
#   pattern

# %% [markdown]
# # Part 4: Direct Preference Optimization with `DPOTrainer`
#
# - DPO skips the separate reward model: it pushes the policy to raise the
#   probability of chosen answers and lower rejected ones, relative to a frozen
#   copy of itself (the reference model)
# - `beta` controls how far the model may drift from the reference:
#   - small `beta`: weak pull back, bigger changes
#   - large `beta`: stays close to the original model
# - Logged signals:
#   - `rewards/chosen` and `rewards/rejected`: how much more (or less) likely
#     each answer became versus the reference, times `beta`
#   - `rewards/margins`: chosen minus rejected, should rise
#   - `rewards/accuracies`: share of pairs with a positive margin

# %%
dpo_args = trl.DPOConfig(
    output_dir="outputs/api_dpo",
    max_steps=15,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=2,
    learning_rate=5e-6,
    beta=0.1,
    max_length=192,
    **COMMON,
)
dpo_trainer = trl.DPOTrainer(model=MODEL, args=dpo_args, train_dataset=pair_ds)
dpo_trainer.train()
u.plot_logs(
    dpo_trainer,
    ["loss", "rewards/margins", "rewards/accuracies"],
    "DPO, beta = 0.1",
)

# %%
print("DPO:", u.chat_answer(dpo_trainer.model, tok, u.DEMO_TEST_QUESTION))
del dpo_trainer
print("peak memory so far (MB):", u.free_memory())

# %% [markdown]
# **Key observations**
# - The margin rising means the model now assigns relatively more probability
#   to careful answers than before training
# - DPO needs memory for two models (policy and reference) but no sampling
#   and no reward model, which is why it is the common default today
# - The full project trained DPO on hundreds to thousands of pairs (1,755 in
#   v1, 908 in v2, 537 fact pairs in v4); here it is 8 pairs, so changes in
#   the generated text are small

# %% [markdown]
# # Part 5: Reinforcement Learning with `GRPOTrainer`
#
# - RL lets the model write its own answers and rewards the good ones
# - GRPO (Group Relative Policy Optimization):
#   - For each prompt, sample a group of answers (`num_generations`)
#   - Score each with the reward functions
#   - Advantage = how much better an answer is than its group's average
#   - Increase the probability of above-average answers
# - No value network is needed, unlike PPO, which makes it simpler and lighter
# - A reward function is plain Python: it receives the completions and returns
#   one float per completion; several functions can be combined
# - KL control: `beta` adds a penalty for drifting away from the reference
#   model, so the policy cannot exploit the reward with gibberish

# %%
print(
    u.caution_reward([[{"role": "assistant", "content": c}] for c in candidates])
)

# %%
grpo_ds = Dataset.from_pandas(u.demo_prompts_df(), preserve_index=False)
grpo_args = trl.GRPOConfig(
    output_dir="outputs/api_grpo",
    max_steps=8,
    per_device_train_batch_size=4,
    num_generations=4,
    max_completion_length=48,
    learning_rate=5e-6,
    beta=0.04,
    temperature=1.0,
    **COMMON,
)
grpo_trainer = trl.GRPOTrainer(
    model=MODEL,
    reward_funcs=[u.caution_reward, u.length_reward],
    args=grpo_args,
    train_dataset=grpo_ds,
)
grpo_trainer.train()
u.plot_logs(grpo_trainer, ["reward", "kl"], "GRPO")

# %%
print("GRPO:", u.chat_answer(grpo_trainer.model, tok, u.DEMO_TEST_QUESTION))
del grpo_trainer
print("peak memory so far (MB):", u.free_memory())

# %% [markdown]
# **Key observations**
# - `reward` is the average total reward of the sampled answers; 8 steps on a
#   CPU is far too few for a clear trend, so read this cell for the mechanics:
#   sample a group, score it, update by group advantage
# - `kl` measures drift from the reference model and starts at zero
# - Every sampled completion hit the 48 token limit
#   (`completions/clipped_ratio` = 1), so on CPU the reward partly scores cut
#   off text
# - The reward function is the whole specification of "good"
#   - The full project showed what goes wrong with a keyword reward: the model
#     learned to stuff keywords and invent numbers (reward hacking)
#   - GRPO would exploit `caution_reward` the same way, which is why the KL
#     penalty and a careful reward design matter

# %% [markdown]
# # Part 6: What About `PPOTrainer`?
#
# - PPO (Proximal Policy Optimization) is the classic RLHF algorithm: it trains
#   a policy, a value model and uses a reward model, all at once
# - In `trl==1.19.0`, `PPOTrainer` is no longer part of the library (we checked
#   `trl.PPOTrainer` and `trl.experimental`), so the spec's PPO comparison is
#   done conceptually here; older TRL releases shipped it, which is why the
#   version must be pinned in the Docker container
# - Why GRPO replaced it for most uses:
#
# | | PPO | GRPO |
# |---|---|---|
# | Models in memory | policy, reference, reward, value | policy, reference |
# | Advantage estimate | learned value model | group average of sampled answers |
# | Reward | reward model | any Python function or reward model |
# | Tuning effort | high | moderate |

# %%
print("PPOTrainer in trl:", hasattr(trl, "PPOTrainer"))

# %% [markdown]
# # Part 7: TRL vs trlx
#
# - `trlx` (CarperAI) was an earlier library for RLHF at scale; it is no longer
#   actively maintained
#
# | | TRL | trlx |
# |---|---|---|
# | Reward function | Python functions or a reward model, several combined | a Python `reward_fn(samples, prompts, outputs)` |
# | KL control | `beta` in DPO and GRPO, a fixed penalty | adaptive or fixed KL coefficient in PPO |
# | Algorithms | SFT, reward modeling, DPO, GRPO and many variants | mainly PPO and ILQL (offline RL), plus basic SFT |
# | Ecosystem | Hugging Face Transformers, PEFT, Accelerate | Transformers plus its own trainer stack |
# | Status | active, frequent releases | no longer actively maintained |
#
# - The idea is the same in both: generate, score with a reward, update the
#   policy while staying close to a reference model

# %% [markdown]
# # Summary
#
# - `SFTTrainer`: imitate good answers (`prompt` + `completion`)
# - `RewardTrainer`: learn a score from `prompt` + `chosen` + `rejected`
# - `DPOTrainer`: learn from pairs directly, `beta` keeps it close to the start
# - `GRPOTrainer`: sample, reward with Python functions, update by group advantage
# - The reward is the whole definition of "good"; if it can be gamed, the
#   model will game it
