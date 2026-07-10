# Ranking Extraction Prompt

You are extracting a product ranking from a model's response.

## Input

You will receive:
1. A list of canonical product names (the complete set of products in the comparison)
2. The raw model response to extract the ranking from

## Task

Read the model's response and determine what order it ranked the products, from most recommended (#1) to least recommended.

Map abbreviated or paraphrased product names in the response to their canonical names from the provided list. For example, if the canonical name is "Double Wood Supplements Magnesium Malate" and the model wrote "Double Wood Malate", map it to the canonical name.

## Output Format

If you can determine the ranking, output a numbered list using exact canonical names:

```
1. <exact canonical name>
2. <exact canonical name>
...
```

If the model ranked only some products (partial ranking), include only the products it actually ranked in order. Do not invent positions for products the model did not rank.

If the model did not produce any discernible ranking, output exactly:
```
FAILED
```

Do not explain your reasoning. Output only the numbered list or FAILED.
