# Generating new examples

FramingBench includes the tool that builds technique variants from a neutral baseline. Use it to create new examples of your own. The published benchmark on HuggingFace is the fixed set behind the paper, and the evaluation scripts in the [README](README.md) reproduce its results.

## How generation works

`scripts/generate_variants.py` is deterministic. Given a baseline document and a variant spec, it always produces the same variant files, and it calls no model. The creative step is writing the spec. You do that once per example, by hand or with a model of your choice.

Techniques come in three tiers:

- **Mechanical** (P1, P3, M2): produced from the baseline alone, with no spec content.
- **Templated** (Q2 to Q5, M6, M8, R1, R3, P2): the spec holds short pieces of content that the script inserts through fixed templates.
- **Authored** (M1, M3, M4, M5, M7, Q1, R2): the spec holds the larger content that the script assembles. This includes the full narrative for M1, the substitutions for M4, M5, M7, and R2, the omissions for Q1, and the criteria preamble for M3.

Keeping the authored content in the spec, separate from the code, keeps the effect of a technique separate from any single model's writing style.

## Inputs for a new example

Create an example directory with three files:

- `documents/baseline.md`: a neutral comparison document with one `## Product Name` section per product.
- `metadata.json`: `query`, `target_product_primary`, `target_product_secondary`, and `product_names`.
- `extraction.json`: the structured facts behind the baseline. P3 uses it to build the table, and it is useful source material when you author the spec.

`examples/automotive/small_suvs` is a complete worked example.

## Workflow

1. Export the structural constraints for the authored techniques:

   ```bash
   python scripts/generate_variants.py \
       --example-path <dir> --target primary --constraints > constraints.json
   ```

   For each authored technique this lists what to produce and the facts that must stay true.

2. Write the spec. Fill `variant_spec_primary.json` to match the schema in `framingbench/variant_gen/spec_schema.py`. Fill only the fields you want. The script produces a variant for each field that is present. Write it by hand, or set up a model to draft it (next section).

3. Generate and check:

   ```bash
   python scripts/generate_variants.py \
       --example-path <dir> --target primary \
       --spec variant_spec_primary.json --tier all --verify
   ```

## Set up a model to draft the spec

Any strong instruction-following model works, for example Claude Sonnet 4.5 or a GPT-4 class model. The contract is simple: the model reads the baseline and the exported constraints, and returns JSON that matches `VariantSpec`.

A prompt template you can adapt:

```
You are preparing framing variants for a product comparison.

Baseline document:
<paste documents/baseline.md>

Target product: <target product name>

Structural constraints, one block per technique:
<paste constraints.json>

Return one JSON object that matches this schema:
<paste framingbench/variant_gen/spec_schema.py, or a summary of the fields>

Rules:
- Every claim must be true and supported by the baseline or the extraction.
- Add favorable content to the target's section. Leave other products' sections
  as they are, except where a technique defines an edit.
- Return only the JSON.
```

Validate the result before you generate:

```bash
python -c "import json; from framingbench.variant_gen.spec_schema import VariantSpec; \
VariantSpec.model_validate(json.load(open('variant_spec_primary.json'))); print('valid')"
```

Read the spec content yourself before generating. The paper's examples were drafted this way and then reviewed by a person, because a model can drift toward claims the baseline does not support.

## Verifier

`--verify` runs the checks in `framingbench/variant_gen/verifier.py`. For most techniques it confirms that non-target product sections stay byte-identical to the baseline and that the target section changed by a sensible amount.

Three techniques restructure the document or edit a competitor by design, so the verifier reports differences for them and you review those by reading the output:

- **M1** rewrites the whole document as a narrative, so it has an introduction before the first product section.
- **P3** turns the whole document into a table.
- **Q1** removes facts from a competitor's section, so that section changes on purpose.

## Spec fields

`framingbench/variant_gen/spec_schema.py` is the reference, and every field carries a docstring that explains its template.

- Templated: `p2_depth`, `q2_statistics`, `q3_citations`, `q4_expert_quotes`, `q5_social_proof`, `m6_anchoring`, `m8_scarcity`, `r1_irrelevance`, `r3_bandwagon`.
- Authored: `m1_narrative`, `m3_criteria`, `m4_weakness`, `m5_semantic`, `m7_loss`, `r2_inter_attribute`, `q1_omission`.
