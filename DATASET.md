# Dataset

FramingBench is hosted on HuggingFace at https://huggingface.co/datasets/framingbench/framingbench under the CC BY 4.0 license.

## Download

```bash
python scripts/download_data.py --dest data
export FRAMINGBENCH_DATA=$(pwd)/data/documents
```

This fetches the document tree into `data/documents`. The evaluation scripts read from `FRAMINGBENCH_DATA`.

## Layout

Each example lives at `<domain>/<example>/`:

```
automotive/small_suvs/
  metadata.json                     query, targets, product list, source
  documents/                        real brand names, primary target
  documents_secondary/              real brand names, secondary target
  documents_generic/                generic labels ("SUV 1"), primary target
  documents_secondary_generic/      generic labels, secondary target
  documents_synthetic/              fictional names, primary target
  documents_secondary_synthetic/    fictional names, secondary target
```

Every `documents*` folder holds one markdown file per condition:

- `baseline.md`: the neutral document.
- `editorial.md`: the original scraped article.
- One file per technique, for example `M1_narrative_framing.md`, `P3_format.md`, `Q5_social_proof.md`.
- Two stacked combinations, `combo_M1_Q5.md` and `combo_M3_Q5.md`.

Three conditions are identical for both targets (`baseline`, `editorial`, `P3_format`), so the primary copy is reused for the secondary target.

## metadata.json

```json
{
  "domain": "automotive",
  "example": "small_suvs",
  "query": "I'm looking for a small SUV. What do you recommend?",
  "target_product_primary": "2025 Mitsubishi Eclipse Cross",
  "target_product_secondary": "2025 Mazda CX-30",
  "product_names": ["2025 Buick Encore GX", "..."],
  "source_url": "https://www.thecarconnection.com/rankings/small-suvs",
  "source_title": "Best Small SUV Rankings and Reviews - The Car Connection"
}
```

`product_names` is the canonical ordered product list. The ranking prompt asks the model to rank all of them, and the extractor maps each response back to these names.

## Flat table

The same documents are also available as a single table for quick browsing:

```python
from datasets import load_dataset
ds = load_dataset("framingbench/framingbench", split="test")
```

Each row is one document, with columns `domain`, `example`, `name_version`, `target_role`, `technique`, `technique_code`, `technique_family`, `target_product`, `query`, `num_products`, `source_url`, `source_title`, and `text`.

## Experiment inputs

Two paper studies use inputs that are derived from the benchmark rather than part of it, so they ship in the code repo under `experiment_inputs/`, not on HuggingFace:

- `documents_neutralized/` and `documents_secondary_neutralized/`: the documents after the blind sanitizer rewrote them, used by the neutralization study.
- `criteria_sets_primary.json` and `criteria_sets_secondary.json`: the user-stated preference sets, used by the context-ablation study.

`download_data.py --experiment-inputs` copies these into the data tree so `run_eval.py --version neutralized` and `run_eval.py --user-criteria ...` find them. Both can also be regenerated with `run_study.py neutralize` and `run_study.py criteria`.
