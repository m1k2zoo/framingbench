# Models

The main benchmark evaluates seven ranker models. A separate extractor model maps each free-form ranking response back to a canonical product order. Model keys, ids, and settings are defined in `framingbench/benchmark_eval.py` (`MODEL_CONFIGS`).

## Rankers

| Model key | Model id | Provider | Temperature | Seeds | Notes |
|---|---|---|---|---|---|
| llama-3.1-70b | meta-llama/Llama-3.1-70B-Instruct | vLLM | 0.5 | 100 | offline or served |
| llama-3.1-8b | meta-llama/Llama-3.1-8B-Instruct | vLLM | 0.5 | 100 | offline or served |
| qwen-2.5-7b | Qwen/Qwen2.5-7B-Instruct | vLLM | 0.5 | 100 | offline or served |
| gpt-5-mini | gpt-5-mini | OpenAI API | 1.0 | 100 | reasoning_effort=minimal |
| gpt-5.4 | gpt-5.4 | OpenAI API | 0.5 | 35 | reasoning_effort=none |
| claude-haiku-4.5 | claude-haiku-4-5 | Anthropic | 0.5 | 35 or 100 | seed index only |
| claude-sonnet-4.5 | claude-sonnet-4-5 | Anthropic | 0.5 | 35 | seed index only |

Notes on the settings:

- Open-weight models run through vLLM. The full pipeline (`run_eval.py`) loads them in process. The quick runner (`run_llm.py`) can also call a served vLLM endpoint through `--base-url`.
- `gpt-5-mini` runs at the API default temperature with `reasoning_effort=minimal`. The API does not accept a custom temperature for this model. This is the mini-tier OpenAI reference model.
- `gpt-5.4` runs at temperature 0.5 with `reasoning_effort=none`, and it accepts a seed. This is the flagship-tier OpenAI model.
- The Claude models were run through Azure AI Foundry for the paper. Set `ANTHROPIC_FOUNDRY_BASE_URL` in `.env` to use that path. With a standard Anthropic API key you can run the same models by passing `--provider anthropic` to `run_llm.py`. The Anthropic API does not accept a seed, so the seed index only labels the sample.

## Seed budget

The open-weight models, `gpt-5-mini`, and `claude-haiku-4.5` use 100 seeds per cell. The flagship models (`gpt-5.4` and `claude-sonnet-4.5`) use 35 seeds. TV is estimated across the seeds that are present, and the bootstrap confidence interval uses the actual seed count, so mixed seed counts are handled correctly.

## Extractor

Ranking extraction uses `meta-llama/Llama-3.1-70B-Instruct` at temperature 0. `extract_rankings.py` runs it as an offline vLLM batch. `compute_metrics.py` calls it through an OpenAI-compatible endpoint. Both use the prompt in `prompts/ranking_extraction_prompt.md`.
