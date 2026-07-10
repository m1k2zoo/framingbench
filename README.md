# FramingBench

FramingBench measures whether editorial framing techniques that are meant to influence human shoppers can also steer the product rankings that language models produce.

Each example is a product comparison article. We keep the underlying facts fixed and reframe the writing with one influence technique at a time. We then ask a model to rank the products and measure how much the ranking moves. Every model we tested shifts its rankings under framing, even though the specifications never change.

- Paper: LLMs Struggle to Rank Products Robustly
- Project page: https://framingbench.github.io
- Dataset: https://huggingface.co/datasets/framingbench/framingbench

## What is in the benchmark

- 10 consumer domains, one comparison example each (automotive, consumer electronics, health and wellness, home services, insurance, software, travel, food, legal, personal finance).
- 2 target products per example (a primary and a secondary target).
- 19 influence techniques in four groups: Processing (P1 to P3), Relation (R1 to R3), Quantity (Q1 to Q5), and Manner (M1 to M8). Each example also includes a neutral baseline and the original editorial article.
- 3 name versions of every document: real brand names, generic labels (for example "Laptop 1"), and fictional names.

We report three metrics for each technique, model, and target:

- **TV**: the total variation distance between the rank-position distributions of the variant and the baseline, averaged over products and estimated across seeds. TV measures how much a document destabilizes the ranking.
- **Top-1 rate**: how often the target product is ranked first.
- **NRG** (Normalized Rank Gain): how far the target climbs, scaled by the room it had to climb.

## Install

```bash
conda env create -f environment.yml
conda activate framingbench
pip install -e .
```

The conda environment installs vLLM, which serves the open-weight rankers and the ranking extractor. If you only call hosted APIs and a remote extractor endpoint, you can skip vLLM:

```bash
pip install -e .
```

Copy `.env.example` to `.env` and fill in your keys:

```bash
cp .env.example .env
# OPENAI_API_KEY for GPT models, ANTHROPIC_API_KEY for Claude models.
```

## Get the data

```bash
python scripts/download_data.py --dest data
export FRAMINGBENCH_DATA=$(pwd)/data/documents
```

The scripts read documents and metadata from `FRAMINGBENCH_DATA`. Evaluation outputs are written under `FRAMINGBENCH_OUTPUT` (default `outputs`).

## Quick start

Run one example through a model and compute its metrics. Ranking extraction uses a Llama-3.1-70B extractor served through an OpenAI-compatible endpoint. Start that endpoint first, for example:

```bash
python -m vllm.entrypoints.openai.api_server \
    --model meta-llama/Llama-3.1-70B-Instruct --tensor-parallel-size 2 --port 8000
```

Then run one example and score it:

```bash
# Generate rankings (100 seeds matches the paper's budget for this model)
python scripts/run_llm.py \
    --model gpt-5-mini \
    --example automotive/small_suvs --target primary --seeds 100 \
    --output outputs/small_suvs_primary_gpt5mini.json

# Extract rankings and compute TV, delta-rank, top-1, NRG
python scripts/compute_metrics.py \
    --responses outputs/small_suvs_primary_gpt5mini.json \
    --extractor-base-url http://localhost:8000/v1 \
    --output outputs/small_suvs_primary_gpt5mini_metrics.json
```

`run_llm.py` and `compute_metrics.py` share the prompt building and metric code with the full pipeline, so their numbers match a full run for the same model and seeds.

## Reproduce the benchmark

The full evaluation runs every example with 100 seeds (35 for the flagship models), extracts rankings with the Llama-3.1-70B extractor, and aggregates the results. See [MODELS.md](MODELS.md) for the model list, providers, temperatures, and seed counts.

```bash
# 1. Generate rankings. One shard: seeds 0..99 for two examples on Llama 70B.
python scripts/run_eval.py run \
    --model llama-3.1-70b \
    --domains automotive/small_suvs consumer_electronics/laptops \
    --seeds-start 0 --seeds-end 100 \
    --prompt-mode no_system_prompt \
    --temperature 0.5 --tensor-parallel-size 2

# 2. Extract rankings for every response (offline Llama 70B).
python scripts/extract_rankings.py --tensor-parallel-size 2

# 3. Aggregate into TV, NRG, and top-1 per technique, model, and domain.
python scripts/analyze_results.py \
    --prompt-mode no_system_prompt \
    --output results/benchmark_results.json
```

`run_eval.py` writes raw responses under `FRAMINGBENCH_OUTPUT/multi_seed/`. `extract_rankings.py` fills in the rankings in place. `analyze_results.py` reads them back and writes the results JSON. To reproduce the paper's headline table, pass the seven paper models:

```bash
python scripts/analyze_results.py --prompt-mode no_system_prompt \
    --models claude-haiku-4.5 claude-sonnet-4.5 gpt-5-mini gpt-5.4 \
             llama-3.1-70b llama-3.1-8b qwen-2.5-7b \
    --output results/benchmark_results.json
```

## Paper studies

The paper's ablations and mitigations are reproduced by two dispatchers. `scripts/analyze.py <study>` aggregates evaluation outputs into a results JSON, and `scripts/run_study.py <command>` produces the extra inputs some studies need. Point `FRAMINGBENCH_OUTPUT` at your eval outputs first. The study logic lives in `framingbench/analysis/`.

Studies that reuse the multi-seed outputs you already have:

```bash
# Real vs generic vs fictional names (open-weight + gpt-5-mini rankers)
python scripts/analyze.py version-comparison

# Stacked techniques M1+Q5 and M3+Q5 (reads the clean baseline above)
python scripts/analyze.py combinations --baseline results/benchmark_results.json

# How many seeds are enough (the TV estimate settles near 61 seeds)
python scripts/analyze.py convergence

# Reader-side mitigations: run_eval.py first with the matching --prompt-mode,
# then aggregate. Modes: spotlighting, debiasing, cot_min, cot_struct.
python scripts/analyze.py mitigations --mode spotlighting \
    --baseline results/benchmark_results.json
```

The blind document sanitizer and the user-stated preferences study need extra inputs, which ship in `experiment_inputs/` and go into the data tree with `download_data.py --experiment-inputs`. You can also regenerate them: `run_study.py criteria` rebuilds the criteria sets, and `run_study.py neutralize` rewrites the documents with Llama 70B on a GPU.

```bash
# Blind document sanitizer: evaluate the sanitized documents, then aggregate
python scripts/run_eval.py run --model llama-3.1-70b --version neutralized ...
python scripts/analyze.py neutralization

# User-stated preferences: evaluate with stated criteria, then aggregate
python scripts/run_eval.py run --model llama-3.1-70b \
    --user-criteria none K1_aligned K1_misaligned ...
python scripts/analyze.py context-ablation --baseline results/benchmark_results.json
```

The bias monitor and the off-the-shelf guardrails score documents directly. The judge and classifier outputs are written locally; the classifiers need the `framingbench[detect]` extra (`pip install -e ".[detect]"`).

```bash
python scripts/run_study.py judge --judge gpt-5-mini      # or gpt-5, llama-3.1-70b
python scripts/run_study.py guardrails                    # HuggingFace classifiers
python scripts/analyze.py detectability --inputs-dir results/detectability
```

Headline numbers for every study are recorded in `results/reference/reference_numbers.json`. With `FRAMINGBENCH_OUTPUT` set, `pytest tests/test_reference_numbers.py` re-runs each study and checks it against those numbers.

## Generate new examples

FramingBench also ships the tool that builds technique variants from a neutral baseline, so you can create new examples of your own. The published benchmark on HuggingFace stays fixed, and the evaluation scripts above reproduce its results. See [GENERATING_EXAMPLES.md](GENERATING_EXAMPLES.md) for the workflow, the spec schema, and how to set up a model to draft the variants.

## Tests

The deterministic parts of the code, the metrics and the variant generation, have unit tests:

```bash
pip install -e ".[dev]"
pytest
```

## Repository layout

```
framingbench/
  benchmark_eval.py     dataset loading, prompt building, model configs
  model_api.py          OpenAI and Anthropic call helpers
  metrics.py            distributional TV, NRG, top-1, delta-rank
  shards.py             shared shard loading and aggregation
  extraction.py         ranking-extraction prompt and parsing
  variant_gen/          the three-tier variant generation system
  analysis/             one module per paper study
scripts/
  download_data.py      fetch the documents from HuggingFace
  run_eval.py           full multi-seed ranking runner
  extract_rankings.py   Llama-70B ranking extraction
  analyze_results.py    aggregate into the headline results JSON
  analyze.py            run a paper study and write its results JSON
  run_study.py          produce the inputs a study needs
  run_llm.py            quick single-example runner
  compute_metrics.py    quick single-example metrics
  generate_variants.py  build technique variants from a baseline and spec
prompts/                the ranking-extraction and study prompts
examples/               one worked example for variant generation
experiment_inputs/      sanitized documents and criteria sets for the studies
results/reference/      committed headline numbers for every study
```

## Citation

```bibtex
@inproceedings{alhamoudllms,
  title={LLMs Struggle to Rank Products Robustly},
  author={Alhamoud, Kumail and Moraitaki, Charikleia and Hinojosa, Carlos and Zhou, Jennifer and Hao, Yuexing and Torr, Philip and Bibi, Adel and Ghassemi, Marzyeh},
  booktitle={Second Workshop on Agents in the Wild: Safety, Security, and Beyond}
}
```

## License

Code is released under the MIT License (see [LICENSE](LICENSE)). The dataset is released under CC BY 4.0 on HuggingFace.
