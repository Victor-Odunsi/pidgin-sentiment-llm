# Nigerian Pidgin sentiment with a fine-tuned small LLM

A learning project: QLoRA fine-tuning of Qwen3-1.7B to classify Nigerian Pidgin tweets as
positive, negative or neutral with structured JSON output, served with vLLM behind a FastAPI
gateway on AWS, and benchmarked for quality and serving performance.

Status: work in progress. See [docs/NOTES.md](docs/NOTES.md) for the plan and decision log.

## Data

AfriSenti (SemEval 2023 Task 12), Nigerian Pidgin (pcm) subset, licensed CC BY 4.0.
Tweets are not redistributed in this repo; `data/download.py` fetches them from the source.

Muhammad et al. "AfriSenti: A Twitter Sentiment Analysis Benchmark for African Languages" (2023)
and Muhammad et al. "NaijaSenti: A Nigerian Twitter Sentiment Corpus for Multilingual Sentiment
Analysis" (LREC 2022).

## Quick start

```bash
uv sync
cp .env.example .env   # fill in tokens
uv run python data/download.py
uv run pytest
```

## Licence

Code: Apache 2.0. Data: see the dataset's own licence (CC BY 4.0). Base model: Qwen3-1.7B (Apache 2.0).
