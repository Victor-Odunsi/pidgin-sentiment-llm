# Notes

## TODO

- [x] Stage 0: repo skeleton
- [x] Stage 1: data (download, explore, prepare, tests)
- [ ] AWS (manual): check G and VT quota in eu-west-2, confirm g5.xlarge offered, note London price, set a budget alert
- [ ] Accounts: HF token, W&B key in `.env`
- [ ] Stage 2: eval harness and prompts
- [ ] Stage 3: baselines on dev (zero-shot, few-shot)
- [ ] Stage 4: robustness sets
- [ ] Stage 5: QLoRA training on Colab
- [ ] Stage 6: final test eval and error analysis
- [ ] Stage 7: publish adapter and model card
- [ ] Stage 8: infra scripts and vLLM on g5.xlarge
- [ ] Stage 9: gateway, Docker Compose, Prometheus and Grafana
- [ ] Stage 10: serving benchmarks
- [ ] Stage 11: README, diagram, write-up

## Decision log

**2026-12-17. Task: sentiment only.** No public Nigerian Pidgin intent dataset was found.
InjongoIntent covers 16 African languages but not pcm. MasakhaNEWS pcm (topic) was dropped
because its card text says non-commercial.

**2026-12-17. Dataset: AfriSenti pcm.** CC BY 4.0 on both the HF card and the SemEval GitHub repo.
Official splits: train 5,122, dev 1,282, test 4,155. NaijaSenti holds the same tweets, but its HF
card says CC BY-NC-SA 4.0 while its GitHub says CC BY 4.0, so we load from AfriSenti and cite both.
The HF loaders use dataset scripts that current `datasets` no longer runs, so we download the TSVs from GitHub.
- https://huggingface.co/datasets/shmuhammad/AfriSenti-twitter-sentiment
- https://github.com/afrisenti-semeval/afrisent-semeval-2023

**2026-12-17. Test set policy.** Use the official test split, held out until Stage 6. Its SHA256
is recorded in `data/manifest.json` and checked by the final eval.

**2026-12-17. Base model: Qwen3-1.7B.** Apache 2.0, ungated, text only. Thinking mode will be off for
classification. Rejected: Qwen2.5-3B (research licence, non-commercial), Llama 3.2 (naming rule, gated),
Gemma (separate terms not yet read). Stretch: Qwen3-4B.
- https://huggingface.co/Qwen/Qwen3-1.7B

**2026-12-17. Serving: g5.xlarge (A10G 24 GB) in eu-west-2 (London).** Closer to Lagos (WAT).
London price not yet verified; us-east-1 is about $1.006/hr per third-party price sites.
vLLM docs list compute capability 7.5+ (so T4 also works). Latest vLLM release seen: v0.35.0, built for CUDA 13.

**2026-12-17. Tooling: uv + pyproject.toml.** Dependency groups added stage by stage.

**2026-12-17. Data files and pin.** Using `SubtaskA/{train,dev,test}/pcm_*.tsv` (columns ID, tweet, label)
at commit `5aec3cf` (main, 2024-01-10). `data/pcm/*.tsv` holds the same tweets without IDs.
Actual rows: train 5,121, dev 1,281, test 4,154 (the HF card is one higher per split, likely counting the header).

**2026-12-17. Finding: strong imbalance and label shift.**

| split | negative | positive | neutral |
|---|---|---|---|
| train | 3,241 (63.3%) | 1,808 (35.3%) | 72 (1.4%) |
| dev | 813 (63.5%) | 447 (34.9%) | 21 (1.6%) |
| test | 2,326 (56.0%) | 1,397 (33.6%) | 431 (10.4%) |

Neutral is 7x more common in test than in train/dev. Macro F1 will be dominated by how well we
handle neutral, and dev (21 neutral) is a weak signal for it. Decide in Stage 1 step 3 / Stage 2
how to handle this (class weighting or oversampling, report per-class F1, do not tune on test).

**2026-12-18. Imbalance policy.** Keep the official splits (test untouched, comparable with published work).
Handle imbalance in training only (oversample neutral or weight the loss), and report per-class F1 and the
confusion matrix next to macro F1. No stratified re-split experiment.

**2026-12-18. Finding: leakage and label noise in the official splits** (`data/explore.py`).
After normalization (lowercase, strip punctuation/emoji/@user/URLs): 1,013 of 5,121 train tweets
(20%) and 266 dev tweets also appear in test; 258 dev tweets appear in train. Train has 512
duplicate rows, 31 groups with conflicting labels. Duplicates shared with test carry a different
label in 124 of 1,014 (train) and 24 of 266 (dev) cases, so expect roughly 10% label noise.
Spot checks also show "neutral" tweets that read as negative. Tweets are short: Qwen3 tokens p99 about 65, max 77.

**2026-12-18. Cleaning policy** (`data/prepare.py`, report in `data/prepare_report.json`).
- test: unchanged (official 4,154 rows, raw hash checked).
- train: drop tweets also in test, dedupe, drop conflicting-label groups.
- dev: drop tweets also in test or raw train, dedupe, drop conflicting-label groups.
Our model never sees a test tweet in training, so the full test set is a fair benchmark for
all three systems. Caveat for the write-up: published results trained on the official train
split likely benefit from the leak, so they are not directly comparable.
Oversampling or loss weighting for neutral happens at training time, not here.
Planned max_seq_len: 256 (prompt + tweet + JSON answer).

**2026-12-18. AWS.** g5.xlarge confirmed listed in eu-west-2 (not free tier). Paid from about $130 of credits.
The instance's 250 GB NVMe is instance store: wiped on stop, so model weights and results must live on EBS or S3.

**2026-12-18. No relabelling.** Label noise is left in place and reported as a limitation (priority is
learning LLM fine-tuning and serving). Test labels are never changed; the Stage 6 error analysis will count
cases where the label itself looks wrong.

**2026-12-18. Classical baseline added** (`eval/baseline_tfidf.py`): TF-IDF char 2-5 + word 1-2 grams,
logistic regression, class_weight=balanced. scikit-learn 1.10 deprecates `C`; we use `alpha` (= 1/C).
Dev (794 rows), best alpha=1.0: accuracy 0.665, macro F1 0.423
(negative 0.751, positive 0.519, neutral 0.000 on 15 examples). Test is scored only in Stage 6.

**2026-12-18. Metrics via scikit-learn** (`eval/metrics.py`, shared by every system). Unparseable or
unknown LLM outputs map to "invalid": wrong for accuracy and recall, excluded from the macro F1 label set,
reported as valid_json_rate and as an extra "invalid" column in the confusion matrix.

**2026-12-18. LLM eval harness.** `eval/prompts.py` (one system prompt shared by zero-shot, few-shot,
fine-tuning and serving; few-shot = 2 train examples per class as prior chat turns, seed 0),
`eval/parse.py` (first JSON object, "sentiment" must be a known label, else invalid),
`eval/llm_eval.py` (Transformers, fp16 on T4, greedy, left padding, `enable_thinking=False`,
max 16 new tokens), `notebooks/eval_baselines.ipynb` (Colab). Verified locally: Qwen3 chat template
supports `enable_thinking` (transformers 5.27.1); `dtype` replaces deprecated `torch_dtype`.

**2026-12-18. Base model changed: Qwen3-1.7B -> Qwen3-4B** (Apache 2.0, ungated; config fetched from HF).
Reason: a model size where QLoRA's memory saving matters. 4.02B params, 36 layers, 8 KV heads, head_dim 128,
tied embeddings. fp16 weights ~8.0 GB (baselines fit a 16 GB T4); QLoRA 4-bit base ~2.7 GB (embeddings stay 16-bit).
KV cache: 2 x 36 x 8 x 128 x 2 bytes = 144 KiB per token. Tokenizer is byte-identical to Qwen3-1.7B, so token
stats and max_seq_len 256 are unchanged. Stage 5 plan: QLoRA (NF4 base + 16-bit LoRA adapters).
Trade-off: about 2.3x slower than 1.7B for eval, training and serving.

**2026-12-21. Stage 3 results: prompted baselines on dev (794 rows, Colab T4, fp16, greedy).**

| system | accuracy | macro F1 | F1 neg | F1 pos | F1 neu | valid JSON | ex/s |
|---|---|---|---|---|---|---|---|
| TF-IDF + logreg | 0.665 | 0.423 | 0.751 | 0.519 | 0.000 | 1.00 | n/a |
| Qwen3-4B zero-shot | 0.572 | 0.405 | 0.743 | 0.436 | 0.037 | 1.00 | 11.96 |
| Qwen3-4B few-shot (6) | 0.520 | 0.356 | 0.735 | 0.303 | 0.029 | 1.00 | 4.64 |

Findings:
- Format is not the problem: 100% valid JSON for both prompts.
- Both prompted LLMs score below TF-IDF. Main cause: label-convention mismatch, not Pidgin understanding.
  The annotators almost never used neutral (1.9% of dev), but the model predicts neutral for 26% (zero-shot)
  and 34% (few-shot) of tweets; neutral precision is about 2%. Spot checks: many of those tweets are arguably
  neutral (ads, plain statements), and several "positive" gold labels read as negative (label noise).
- Few-shot is worse and 2.6x slower: 2 of 6 examples are neutral (33% vs 1.4% in train), which pushes the
  model toward neutral and away from positive (positive recall 0.32 -> 0.19).
- Fine-tuning's job here is to learn the annotators' label convention and class priors.
- Caveat: dev has only 15 neutral tweets, and test has 10.4% neutral, so we will not tune prompts to suppress
  neutral based on dev. Metrics JSON committed under results/dev/; predictions (IDs only) in outputs/.

### 2026-12-23: Stage 5 training data and config
- Format: TRL prompt-completion. `prompt` = the zero-shot eval messages, `completion` = the JSON answer, so
  loss falls only on the answer. Per-example `chat_template_kwargs = {"enable_thinking": false}` puts Qwen3's
  empty think block in the prompt, so training text equals the inference prompt (checked by a test).
- Neutral oversampled 8x in train only (52 -> 416 rows, 10.3%); train 4,022 rows. Dev unchanged (eval loss).
  Script: `train/format_sft.py`.
- Starting config (experimental): QLoRA NF4 + double quant, fp16 compute; LoRA r=16, alpha=32, dropout 0.05,
  all linear layers; lr 2e-4 cosine, warmup 5%; 2 epochs; batch 8 x accum 2; max_length 256.
- Verified API (TRL 1.20.0, PEFT 0.22.0): `max_length` (no `max_seq_length`), `warmup_steps` float < 1 is a
  ratio (no `warmup_ratio`), no `SFTConfig.chat_template_kwargs` (per-example column instead).

### 2026-12-24: Stage 5 run 1 (qwen3_4b_qlora_r16) on dev
| system | acc | macro F1 | F1 neg | F1 pos | F1 neu | valid JSON | ex/s |
|---|---|---|---|---|---|---|---|
| TF-IDF + logreg | 0.665 | 0.423 | 0.751 | 0.519 | 0.000 | 1.00 | n/a |
| Qwen3-4B zero-shot | 0.572 | 0.405 | 0.743 | 0.436 | 0.037 | 1.00 | 11.96 |
| Qwen3-4B QLoRA r16 | 0.723 | 0.465 | 0.795 | 0.599 | 0.000 | 1.00 | 6.58 |

- Fine-tuning beats both baselines: +15 pts accuracy over zero-shot, +5.8 pts accuracy and +4.2 pts macro F1
  over TF-IDF. Valid JSON stays 100%.
- It learned the annotators' convention: neutral predictions fell from 203 to 1. With 8x oversampling it still
  never gets a neutral right (dev has only 15). Neutral is the open problem; test has 431 neutral tweets.
- Slower than base (6.58 vs 11.96 ex/s): the unmerged adapter adds extra matmuls per layer in HF generate.
  Merging (or vLLM's LoRA kernels) should remove most of this; measure in Stage 8/10.
- W&B run shows "Crashed": notebook never called wandb.finish(), so the run was left open when the Colab
  runtime stopped. Logged data is kept. Added wandb.finish() to the notebook.
