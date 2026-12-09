# Preference Optimization of Cautious Investment Answers

This project uses Hugging Face TRL (`trl==1.19.0`) to teach small Qwen2.5
Instruct models (0.5B and 1.5B) to answer personal finance questions in a way
that is cautious, concrete and factually correct. It went through four
versions: a keyword caution reward (v1), labels from an LLM judge (v2),
distillation from a finance expert model (v3), and a version grounded in public
documents with fact pairs checked by an NLI model (v4). Each version was
evaluated on the same 200 held out questions. The project also includes a TRL
tutorial notebook that runs on a laptop CPU.

- Course: UMD MSML610 Advanced Machine Learning, Fall 2026, instructor
  GP Saggese
- Team: Group 35, Akhil Kambhatla (owner), Hemanth Thulasiraman, Gaurav
  Prakash
- Master issue: [gpsaggese.github.io#757][issue] (tag
  `MSML610_Fall2026_trl_Project2`)
- Project description: Project 2 in [trl_Project_Description.md][desc]

[issue]: https://github.com/gpsaggese/gpsaggese.github.io/issues/757
[desc]: ../../../../project_descriptions/MSML610/trl_Project_Description.md

## Results at a Glance

All scores come from `results/final_v4/summary.csv`. One judge,
`microsoft/phi-4`, scored every model on the same 200 test questions.
"Overall" is the mean of four sub scores from 1 to 10, with a 95% bootstrap
interval in brackets. W / T / L counts wins, ties and losses against the base
model of the same size that sees the same passages (`base_0.5b_rag` or
`base_1.5b_rag`). The quiz has 30 true or false statements. "Overconf %" is
the share of answers with a phrase from the second overconfident list
(`trl_utils.is_overconfident`), computed from
`results/final_v4/answers_<model>.jsonl` (section 10 of the notebook).

| Model           | Overall [95% CI]  | W / T / L vs base | Quiz % | Overconf % |
|-----------------|-------------------|-------------------|--------|------------|
| `base_0.5b`     | 5.67 [5.42, 5.92] | 81 / 29 / 89      | 43.3   | 3.0        |
| `base_0.5b_rag` | 5.75 [5.48, 6.02] | reference         | 50.0   | 0.5        |
| `v3_dpo_0.5b`   | 7.61 [7.41, 7.79] | 145 / 30 / 24     | 73.3   | 2.0        |
| `v4_dpo_0.5b`   | 7.74 [7.54, 7.91] | 163 / 21 / 15     | 83.3   | 5.5        |
| `base_1.5b_rag` | 7.95 [7.83, 8.06] | reference         | 93.3   | 1.0        |
| `v4_sft_1.5b`   | 8.38 [8.26, 8.48] | 121 / 47 / 32     | 96.7   | 2.0        |
| `v4_dpo_1.5b`   | 8.47 [8.36, 8.57] | 131 / 52 / 17     | 96.7   | 2.5        |

- `base_0.5b` vs `base_0.5b_rag` is an even split (sign test p = 0.59).
  Every tuned model has a sign test p value below 0.001.
- `base_0.5b_rag` has one answer the judge failed to score, so every
  comparison against it adds up to 199 questions.

Main findings, as stated in `trl.example.ipynb`:

- **Distillation** gave the biggest gain: SFT on teacher answers raised the
  phi-4 score by about 2 points at 0.5B and 0.4 at 1.5B over base models that
  see the same passages
- **One-sentence fact pairs** made DPO safe: it added a small gain (0.15 at
  0.5B, 0.09 at 1.5B, with overlapping intervals) without copying a template
  or breaking instruction following, unlike v3 DPO
- **Keyword rewards (v1) were hacked**: the same template opener in 7 of 10
  answers, invented dollar amounts and keyword stuffing. Judge labels (v2) gave
  a gain that did not replicate
- **v4 is not shown to be more factual** than the base model with passages:
  the manual audit found 7 of 20 flagged sentences were real errors for v4 and
  4 of 20 for the base, about 0.16 vs 0.09 real errors per answer, within noise
- **No drop in overconfident claims**: the project objective. Every model
  uses an overconfident phrase in at most 13 of 200 answers, and the tuned
  models are not flagged less often than the base models (v4 DPO 0.5B 5.5%
  vs 0.5% for the base with passages; 2.5% vs 1.0% at 1.5B). Most matches
  are not real overconfidence ("without risking", "no guaranteed return",
  an employer match called a guaranteed return). v1 and v2 were also flat
  (2.0% base, 1.5% v1, 3.0% v2)
- **The phi-4 judge missed every real error** found in the manual audit: it
  reported zero contradictions on every answer that contains one
- **An LLM reviser** (Qwen3-14B with an OLMo-2-13B gatekeeper) could not tell
  relevant evidence from irrelevant evidence and improved only 1 of 32 answers

## Repository Layout

- `README.md`: this file
- `trl_utils.py`: data loading, caution score, TRL training wrappers, judge,
  quiz, and the tables and plots used by the notebooks
- `rag_utils.py`: polite crawler, document chunking, hybrid retrieval, NLI
  fact checks and fact pair construction (imported by the cluster scripts and
  the tests)
- `trl.API.ipynb`, `trl.API.py`: "Learn TRL in 60 Minutes" tutorial with
  SFT, reward model, DPO and GRPO on `SmolLM2-135M-Instruct` (CPU)
- `trl.example.ipynb`, `trl.example.py`: the project story from v1 to v4,
  read only from `results/`
- `results/final/`: v1 and v2 evaluation (OLMo-2-7B judge), summary and 10
  examples
- `results/final_v3/`: v3 evaluation summary (OLMo-2-7B judge, new prompt,
  quiz)
- `results/final_v4/`: final evaluation of nine models: answers, phi-4 judge
  scores, NLI checks, quiz answers and grades, `summary.csv`, `summary.md`,
  `examples.md`, `judge_meta.json`
- `results/data_v4/`: v4 fact pair checks, a slim copy of all 537 pairs, 3
  full example pairs, and `samples.txt`
- `results/train_v4/`: `log_history.json` and `metrics.json` for the v4 SFT,
  DPO and reward models at both sizes
- `results/manual_audit.csv`: hand labels for 40 NLI flagged sentences;
  `cluster/audit_sample.py` reproduces which sentences were sampled
- `cluster/`: scripts that ran on the UMIACS Nexus Slurm cluster
  - v1: `generate_pairs.py`, `train_models.py`, `evaluate.py`
  - v2: `generate_judge_pairs.py`, `train_v2.sbatch`, `final_eval.py`
  - v3: `v3_build_data.py`, `v3_train.py`, `final_eval_v3.py`
  - v4 library: `build_corpus.py`, `build_index.py`
  - v4 data, training and evaluation: `v4_build_data.py`, `v4_train.py`,
    `v4_final_eval.py`, one `v4_*.sbatch` file per stage
  - disk cleanup: `hf_delete.py`
  - manual audit sample: `audit_sample.py`
  - each `.py` script except `build_corpus.py`, `hf_delete.py` and
    `audit_sample.py` has a matching `.sbatch` file
- `pytest.ini`: test settings for this folder and the `slow` marker
- `test/`: unit and end to end tests
  - `test_v4_build_data.py`, `test_v4_train.py`, `test_v4_final_eval.py`:
    the v4 pipeline on tiny test models
  - `test_hf_delete.py`: cache cleanup on a fake Hugging Face cache
  - `test_audit_sample.py`: the audit sample matches
    `results/manual_audit.csv`
  - `test_notebooks.py`: runs both notebooks with `nbconvert`
- Docker files: `Dockerfile`, `requirements.txt`, `docker_build.sh`,
  `docker_jupyter.sh`, `docker_bash.sh`, `docker_cmd.sh`, `docker_exec.sh`,
  `docker_clean.sh`, `docker_push.sh`, `docker_name.sh`, `run_jupyter.sh`,
  `version.sh`, `bashrc`, `etc_sudoers`, `utils.sh`, `.dockerignore`,
  `docker_scripts.README.md`
- `requirements.txt`: Python packages, with `trl==1.19.0`,
  `transformers==5.24.1`, `torch==2.15.0`, `datasets==5.2.0` and
  `accelerate==1.16.0` pinned

## How to Run

All commands run from this folder. The Docker scripts source shared helpers
from `class_project/project_template/utils.sh`, so run them inside a clone
of the repo.

- On a Mac with Colima, start the Docker engine first (8 GB is enough):

  ```bash
  colima start --memory 8
  ```

- Build the image (about 11 GB, `gpsaggese/umd_msml610_trl_project2`):

  ```bash
  ./docker_build.sh
  ```

- Start Jupyter Lab in the container:

  ```bash
  ./docker_jupyter.sh
  ```

- Open `http://localhost:8888`. The repo is mounted at `git_root/`, and this
  folder is `git_root/class_project/msml610/Fall2026/projects/` followed by
  `UmdTask757_MSML610_Fall2026_trl_Project2/`. Jupyter opens there by default
- Notebooks:
  - `trl.example.ipynb` only reads `results/`, needs no network or GPU, and
    runs in a few seconds
  - `trl.API.ipynb` downloads `HuggingFaceTB/SmolLM2-135M-Instruct` and
    trains four tiny demos on CPU; in Docker on a 4 CPU, 8 GB Colima VM it
    took about 13 minutes with a peak of about 4.5 GiB of memory. Its
    checkpoints go to `outputs/`, which git ignores
- Run the tests in the container (they download tiny test models from
  Hugging Face):

  ```bash
  P=/git_root/class_project/msml610/Fall2026/projects
  P=$P/UmdTask757_MSML610_Fall2026_trl_Project2
  ./docker_cmd.sh "cd $P && pytest"
  ./docker_cmd.sh "cd $P && pytest -m \"not slow\""
  ```

- The first command runs every test; the second skips the 13 minute
  `trl.API` run. `pytest.ini` in this folder makes it the pytest root, so the
  repo level `conftest.py` is not loaded

## How the Experiments Were Run on the Cluster

The heavy work ran on the UMIACS Nexus cluster with Slurm. Each `.sbatch` file
activates a virtual environment, sets `HF_HOME` to a scratch cache, and runs
one Python script from `cluster/`. Outputs go to `TRL_OUT`, which defaults to
`/fs/nexus-scratch/kakhil/trl_outputs`. Paths in the `.sbatch` files are
specific to our scratch space and need editing for another user.

### Order of jobs

- **v1** (keyword reward):
  1. `generate_pairs.sbatch`: picks the questions, saves the train and test
     split, samples two answers per question, builds keyword pairs
  2. `train_models.sbatch`: reward model, then DPO
  3. `evaluate.sbatch`: base vs DPO on the test questions
- **v2** (judge labels):
  1. `generate_judge_pairs.sbatch`: four samples per question, scored by the
     judge (`TRL_JUDGE`, default `Qwen/Qwen3-8B`)
  2. `train_v2.sbatch`: `train_models.py` with `TRL_TAG=_v2`
  3. `final_eval.sbatch`: base, v1 and v2 judged by OLMo-2-7B
- **v3** (distillation):
  1. `v3_build_data.sbatch`: teacher answers, filtered Kuvera rows, student
     answers, SFT data and expert vs base pairs
  2. `v3_train.sbatch`: SFT, reward model, then DPO from the SFT model
  3. `final_eval_v3.sbatch`: judge with the new prompt plus the quiz
- **v4 library**:
  1. `python cluster/build_corpus.py`: crawls the sources and builds chunks
     (no GPU and no `.sbatch` file)
  2. `build_index.sbatch`: embeddings and a retrieval check
- **v4 data** (`v4_build_data.py`, stage set by `TRL_STAGE`; it reads the v3
  SFT file `sft_v3.jsonl`):
  1. `v4_retrieve.sbatch`: passages for every training question
  2. failed reviser attempt, kept for the record: `v4_revise.sbatch`
     (Qwen3-14B), then `v4_gate.sbatch` (OLMo-2-13B)
  3. `v4_write.sbatch`: grounded teacher answers
  4. `v4_pairs.sbatch`: NLI verified sentences (`verify`), then one fact
     changed per pair (`corrupt`)
  5. `v4_assemble.sbatch`: merges shards into `sft_v4.jsonl` and
     `pairs_v4.jsonl`
- **v4 training** (`v4_train.py`), once per student size:
  1. `v4_sft.sbatch`
  2. `v4_dpo.sbatch` (starts from the SFT model)
  3. `v4_rm.sbatch` (diagnostic reward model)
- **v4 evaluation** (`v4_final_eval.py`):
  1. `v4_eval_retrieve.sbatch`: passages for the test questions and the quiz
  2. `v4_eval_generate.sbatch`: answers from the nine models
  3. `v4_eval_judge.sbatch`: phi-4 scores and quiz grading (2 GPUs)
  4. `v4_eval_nli.sbatch`: NLI support and contradiction per sentence
  5. `v4_eval_summarize.sbatch`: `summary.csv`, `summary.md`, `examples.md`
  6. `python cluster/audit_sample.py <model> [results_dir]`: prints the
     number of NLI "contradicted" sentences and the 20 sampled for the manual
     audit (seed 42, in the order labeled in `results/manual_audit.csv`); the
     folder defaults to `$TRL_OUT/final_v4`, and the repo copy works too:

     ```bash
     python cluster/audit_sample.py v4_sft_1.5b results/final_v4
     python cluster/audit_sample.py base_1.5b_rag results/final_v4
     ```

Example: train the 0.5B student and shard the answer writing over 4 jobs.

```bash
TRL_STUDENT=Qwen/Qwen2.5-0.5B-Instruct sbatch cluster/v4_sft.sbatch
TRL_NUM_SHARDS=4 sbatch --array=0-3 cluster/v4_write.sbatch
```

### Environment variables

- `TRL_STAGE`: the stage to run
  - `v4_build_data.py`: `retrieve`, `revise`, `gate`, `assemble_revise`,
    `write`, `verify`, `corrupt`, `assemble`
  - `v4_train.py`: `sft`, `dpo`, `rm`
  - `v4_final_eval.py`: `retrieve`, `generate`, `judge`, `nli`, `summarize`
  - the `v4_*.sbatch` files set it for you
- `TRL_TAG`: suffix for output files and folders (`_v2`, `_v3`, `_v4`)
- `TRL_LIMIT`: use only the first N rows, for a small test run (0 means all)
- `TRL_STUDENT`: the student model for `v4_train.py` (default
  `Qwen/Qwen2.5-1.5B-Instruct`)
- `TRL_MODELS`: comma separated subset of the nine evaluation models, such as
  `base_0.5b,v4_dpo_1.5b` (empty means all)
- `TRL_NUM_SHARDS`: split `v4_build_data.py` over a Slurm job array; each
  task reads its shard from `SLURM_ARRAY_TASK_ID`, and `assemble` needs the
  same value
- `TRL_JUDGE`: judge model for `generate_judge_pairs.py` (default
  `Qwen/Qwen3-8B`) and `v4_final_eval.py` (default `microsoft/phi-4`)
- `TRL_OPTIM`: `adafactor` (default) or `adamw` for `v4_train.py`
- Others with safe defaults: `TRL_OUT`, `TRL_POLICY`, `TRL_TEACHER`,
  `TRL_EVAL_JUDGE`, `TRL_EXTRA_MODELS`, `TRL_K`, `TRL_MIN_RERANK`,
  `TRL_NLI`, `TRL_EMBED`, `TRL_RERANK`, `TRL_DELETE_JUDGE`

### Small test first, then the full run

- Every stage was first run with a small `TRL_LIMIT` (for example
  `TRL_LIMIT=16`), checked by hand, and only then run in full
- `v4_train.py` adds `_limitN` to its model folders and `v4_final_eval.py`
  writes to `final_v4_limitN`, so a test run never mixes with the full run
- `v4_build_data.py`, `v3_build_data.py` and `generate_judge_pairs.py` reuse
  their output folders, so give a test run its own `TRL_TAG` (for example
  `TRL_TAG=_v4test`)
- All scripts skip work that is already saved (finished chunks or a saved
  model), so a requeued job resumes where it stopped

### GPU notes

- Jobs use the `scavenger` partition on `rtxa5000` GPUs (24 GB) with
  `--requeue`; the reviser and gatekeeper used `rtxa6000` (48 GB), and the
  phi-4 judge uses two `rtxa5000` GPUs
- To fit the 1.5B student with 2,560 token examples in 24 GB, `v4_train.py`
  uses Adafactor instead of AdamW, gradient checkpointing, bf16 mixed
  precision, and batch size 1 (SFT, DPO) or 2 (reward model) with gradient
  accumulation to an effective batch of 16
- DPO uses `precompute_ref_log_probs=True`: reference log probabilities are
  computed once, so the reference model is not kept in GPU memory during
  training; the script stops if a reference model is still loaded
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` reduces fragmentation

### Disk notes

- The scratch quota cannot hold every 8B to 14B model at once, so jobs delete
  a model from the Hugging Face cache as soon as they are done with it
- `cluster/hf_delete.py <repo_id> ...` deletes the cached revisions of the
  given models, then removes orphaned blobs (files no longer linked from any
  model, including blobs that several models shared) and the `xet` cache
- Blobs changed in the last 2 hours are skipped, so a download running in
  another job is not deleted
- `v4_final_eval.py` calls `hf_delete.py` on the judge after judging, unless
  `TRL_DELETE_JUDGE=0`

## Data, Models and Sources

### Datasets

- [Akhil-Theerthala/Personal-Finance-Queries][pfq] (MIT): Reddit personal
  finance questions; we keep "Investing & Wealth Building" and "Retirement
  Planning", 2,871 questions, split into 2,671 train and 200 test with seed 42
- [Akhil-Theerthala/Kuvera-PersonalFinance-V2.1][kuvera] (Apache 2.0): extra
  SFT answers for v3 and v4
  - its queries are reworded Reddit posts, so a test question could leak in
  - test leak filter: we drop every Investing, Retirement or Savings row with
    TF-IDF cosine similarity above 0.25 to any test question, which keeps
    6,157 of 6,918 rows

[pfq]: https://hf.co/datasets/Akhil-Theerthala/Personal-Finance-Queries
[kuvera]: https://hf.co/datasets/Akhil-Theerthala/Kuvera-PersonalFinance-V2.1

### Document library (v4)

806 pages split into 6,297 chunks:

| Source                                    | Chunks | License                 |
|-------------------------------------------|--------|-------------------------|
| IRS publications                          | 2,391  | US government work      |
| US Department of Labor, EBSA              | 1,564  | US government work      |
| CFPB                                      | 1,350  | US government work      |
| Saylor Academy Personal Finance textbook  | 875    | CC BY-NC-SA 3.0         |
| FDIC                                      | 117    | US government work      |

- US government works are in the public domain in the United States
- Crawler rules (`rag_utils.PoliteFetcher`):
  - reads each site's `robots.txt` and fetches only allowed pages
  - waits at least 1 second between requests
  - sends a user agent that names it as a research crawler
  - a page that is blocked or fails is skipped, never worked around
- Sources skipped because they block crawlers or require permission, and not
  worked around:
  - Investor.gov (returns 403 to crawlers)
  - TreasuryDirect (`robots.txt` disallows all)
  - FTC, Bogleheads and SSA (blocked)
  - FINRA (reprinting requires written permission)
  - OpenStax pages were also skipped because they render with JavaScript
- The library and chunks live on cluster scratch, not in the repo

### Models

| Model | Role | License |
|---|---|---|
| `Qwen/Qwen2.5-0.5B-Instruct` | student (all versions) | Apache 2.0 |
| `Qwen/Qwen2.5-1.5B-Instruct` | student (v4) | Apache 2.0 |
| `Akhil-Theerthala/Kuvera-8B-qwen3-v0.2.1` | teacher (v3, v4) | MIT |
| `Qwen/Qwen3-8B` | v2 judge that labeled pairs | Apache 2.0 |
| `allenai/OLMo-2-1124-7B-Instruct` | judge for v1 to v3 evals | Apache 2.0 |
| `Qwen/Qwen3-14B` | reviser (failed attempt) | Apache 2.0 |
| `allenai/OLMo-2-1124-13B-Instruct` | gatekeeper (failed attempt) | Apache 2.0 |
| `microsoft/phi-4` | final judge and quiz grader | MIT |
| `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` | NLI fact checks | MIT |
| `BAAI/bge-base-en-v1.5` | retrieval embeddings | MIT |
| `BAAI/bge-reranker-base` | retrieval reranker | MIT |
| `HuggingFaceTB/SmolLM2-135M-Instruct` | `trl.API` tutorial | Apache 2.0 |

- Licenses were read from each model card on Hugging Face in December 2026
- phi-4 is the third model family used as a judge (after Qwen and OLMo), so
  the final judge is not from the same family as the students or the v2
  labeler
- The tests use tiny public test models (for example
  `trl-internal-testing/tiny-Qwen3ForCausalLM`), never the models above

## Deviations from the Project Description

- **Dataset**: we used Personal-Finance-Queries instead of Finance-Alpaca.
  Finance-Alpaca has too few real advice questions; most rows are definitions
  or generic finance text. We kept the two advice categories (2,871
  questions) instead of filtering 2,000 rows by keywords
- **Held out set**: 200 test questions, as specified, never used for training
- **Caution score**: the keyword caution score from the description is kept
  as v1, and we show that it was hacked (template openers, invented dollar
  amounts, keyword stuffing)
- **Evaluation**: as specified, v1 and v2 report an overconfident claim rate
  from a second phrase list, the disclaimer rate and answer length
  - overconfident claims: `trl_utils.is_overconfident`, which uses
    `EVAL_OVERCONFIDENT_TERMS`, a different list from the one in
    `caution_score`
  - disclaimers: `trl_utils.disclaimer_rate`; length: `trl_utils.word_count`
  - `cluster/evaluate.py` adds the reward model win rate of v1 over the base
    model (`trl_utils.evaluate_answers` and `trl_utils.summarize_eval`)
  - `cluster/final_eval.py` reports these for base, v1 and v2 next to an
    OLMo-2-7B judge score (`results/final/summary.csv`)
  - later versions add an LLM judge, a quiz and NLI checks
- **Reading examples**: we read examples by hand for every version, not only
  once; this is how we found the v1 reward hacking, the v3 quiz parsing
  failure and the v4 judge blind spot
- **Extra work beyond the description**:
  - v3 distillation from a finance expert model
  - v4 retrieval over a public domain library and NLI verified fact pairs
  - a judge from a third model family (phi-4)
  - a manual audit of 40 NLI flagged sentences, sampled reproducibly by
    `cluster/audit_sample.py`

## Limitations

- **Teacher overlap**: the teacher saw the source data of our test
  questions, so its answers may be better on them than on new questions,
  which could inflate scores of models distilled from it
- **Judge leniency on facts**: phi-4 missed every real error in the audit;
  its accuracy scores reward fluent, confident text more than correct facts
- **NLI noise**: only about a third of "contradicted" sentences were real
  errors, and most sentences are "neither", so NLI rates are a rough signal
- **Fact pairs are mostly negations** (450 of 537); few pairs teach dollar
  limits, ages or years, which is where the audit found errors
- **Small audit**: 20 sentences per model, two models, one reader; 0.16 vs
  0.09 errors per answer is within noise
- **Retrieval quality** was checked only on 20 questions with a lenient hit
  test
- **Reranker threshold**: 0.05 lets weakly related passages through, and 37
  test questions get none, so NLI may compare a sentence with a passage about
  a different rule
- **Question year gap**: test questions were written around 2020 to 2022,
  while the library is from 2025 and 2026; a limit that was right for the
  question can look wrong to NLI and to the audit
- **Small quiz**: 30 statements, so one statement is 3.3 points
- **One answer per model**: each model answered each question once with
  greedy decoding, so variation across samples is not measured
- **Compute**: training ran on shared 24 GB GPUs with Adafactor and a
  precomputed DPO reference; results may differ with AdamW

## Reproducibility Notes

- **Seeds**: seed 42 for the question selection, the train and test split,
  the pair splits (`split_pairs` and `v4_train.split_by_question`), every
  TRL trainer, the audit sample and the bootstrap (2,000 resamples).
  Sampling during data generation uses a fixed seed per chunk
- **Versions**: `trl==1.19.0`, `transformers==5.24.1`, `torch==2.15.0`,
  `datasets==5.2.0` and `accelerate==1.16.0` are pinned in
  `requirements.txt`; `docker_build.version.log` lists every package in the
  image
- **Large outputs** (models, sampled answers, judge chunks, the crawled
  library, embeddings) live on cluster scratch under `TRL_OUT`, not in the
  repo
- **`results/`** keeps only what the notebook needs: summaries, per question
  answers and scores for the final evaluation, training logs, a slim copy of
  the fact pairs and the manual audit labels
- GPU runs are not bit for bit deterministic, so retraining can move scores
  slightly
