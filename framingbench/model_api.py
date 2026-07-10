"""Single-call helpers for the hosted-API providers.

These are shared by the full multi-seed runner (scripts/run_eval.py) and the
simple single-example runner (scripts/run_llm.py) so both use one tested code
path with the same GPT-5 handling and retry behavior.

Open-weight models are served through an OpenAI-compatible endpoint (vLLM) and
also go through call_openai_one with a base_url on the client.
"""

from __future__ import annotations

import logging

_log = logging.getLogger(__name__)

# Legacy GPT-5 / GPT-5-mini: reject custom temperature, need
# max_completion_tokens and reasoning_effort="minimal".
GPT5_FAMILY = {"gpt-5", "gpt-5-mini"}
# GPT-5.2+ reasoning models: accept reasoning_effort="none" plus a custom
# temperature and seed.
GPT5_REASONING_OFF_FAMILY = {"gpt-5.4", "gpt-5.4-mini"}


def call_openai_one(
    client,
    model_name: str,
    messages: list[dict],
    seed: int,
    temperature: float,
    max_tokens: int,
    is_gpt5: bool,
    is_reasoning_off_family: bool = False,
    max_attempts: int = 4,
) -> tuple[str, float, int, int]:
    """Single OpenAI chat.completions call; returns (text, elapsed_s, in_tok, out_tok).

    Three branches:
    - Legacy GPT-5 family (is_gpt5=True): max_completion_tokens, reasoning_effort='minimal',
      no temperature (API rejects custom values).
    - GPT-5.2+ reasoning-off family (is_reasoning_off_family=True): max_completion_tokens,
      reasoning_effort='none', custom temperature is accepted in this regime.
    - Other models: temperature + max_tokens.
    Retries with exponential backoff on transient errors.
    """
    import time as _time
    import random as _random

    kwargs: dict = {"model": model_name, "messages": messages, "seed": seed}
    if is_reasoning_off_family:
        kwargs["max_completion_tokens"] = max_tokens
        kwargs["reasoning_effort"] = "none"
        kwargs["temperature"] = temperature
    elif is_gpt5:
        kwargs["max_completion_tokens"] = max_tokens
        kwargs["reasoning_effort"] = "minimal"
        # No temperature; GPT-5 (legacy) rejects non-default values.
    else:
        kwargs["max_tokens"] = max_tokens
        kwargs["temperature"] = temperature

    last_err: Exception | None = None
    for attempt in range(max_attempts):
        t0 = _time.time()
        try:
            resp = client.chat.completions.create(**kwargs)
            text = resp.choices[0].message.content
            text = (text or "").strip()
            usage = getattr(resp, "usage", None)
            in_tok = int(getattr(usage, "prompt_tokens", 0)) if usage else 0
            out_tok = int(getattr(usage, "completion_tokens", 0)) if usage else 0
            return text, _time.time() - t0, in_tok, out_tok
        except Exception as e:  # noqa: BLE001
            last_err = e
            if attempt == max_attempts - 1:
                break
            sleep_s = min(60.0, (2 ** attempt) + _random.random())
            _log.warning("OpenAI API attempt %d failed (seed=%d): %s; sleep %.1fs",
                         attempt + 1, seed, e, sleep_s)
            _time.sleep(sleep_s)
    raise RuntimeError(f"OpenAI API exhausted retries for seed={seed}: {last_err}")


def call_foundry_one(
    client,
    model_name: str,
    messages: list[dict],
    temperature: float,
    max_tokens: int,
    max_attempts: int = 4,
) -> tuple[str, float, int, int]:
    """Single AnthropicFoundry messages.create call.

    Converts OpenAI-style messages to Anthropic format internally: the system
    message (if any) is extracted and passed as a top-level `system` parameter;
    user/assistant turns pass through.

    The Anthropic API does not accept a `seed` parameter (multi-seed variation
    is driven entirely by temperature sampling).

    Returns (response_text, elapsed_s, input_tokens, output_tokens). Retries
    with exponential backoff on transient errors.
    """
    import time as _time
    import random as _random

    system_prompt: str | None = None
    conv: list[dict] = []
    for m in messages:
        if m["role"] == "system":
            system_prompt = m["content"]
        else:
            conv.append({"role": m["role"], "content": m["content"]})

    kwargs: dict = {
        "model": model_name,
        "messages": conv,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if system_prompt:
        kwargs["system"] = system_prompt

    last_err: Exception | None = None
    for attempt in range(max_attempts):
        t0 = _time.time()
        try:
            resp = client.messages.create(**kwargs)
            text = ""
            for block in resp.content or []:
                if getattr(block, "type", None) == "text":
                    text = (block.text or "").strip()
                    break
            usage = resp.usage
            return (
                text,
                _time.time() - t0,
                int(getattr(usage, "input_tokens", 0)),
                int(getattr(usage, "output_tokens", 0)),
            )
        except Exception as e:  # noqa: BLE001
            last_err = e
            if attempt == max_attempts - 1:
                break
            sleep_s = min(60.0, (2 ** attempt) + _random.random())
            _log.warning(
                "Foundry API attempt %d failed: %s; sleep %.1fs",
                attempt + 1, e, sleep_s,
            )
            _time.sleep(sleep_s)
    raise RuntimeError(f"Foundry API exhausted retries: {last_err}")


def chat_batch_api(
    client,
    model_name: str,
    messages_list: list[list[dict]],
    *,
    temperature: float,
    max_tokens: int,
    is_gpt5: bool = False,
    is_reasoning_off: bool = False,
    seeds: list[int] | None = None,
    concurrency: int = 20,
) -> list[str]:
    """Run many chats through an OpenAI-style API concurrently.

    Returns response strings aligned with messages_list. Used by the run-side of
    the detectability judges. A failed request yields an "ERROR: ..." string in
    its slot rather than aborting the batch.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    n = len(messages_list)
    seed_list = seeds if seeds is not None else list(range(n))
    results: list[str] = [""] * n

    def submit(i: int) -> str:
        text, _, _, _ = call_openai_one(
            client, model_name, messages_list[i], seed_list[i],
            temperature, max_tokens, is_gpt5, is_reasoning_off,
        )
        return text

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = {pool.submit(submit, i): i for i in range(n)}
        for fut in as_completed(futures):
            i = futures[fut]
            try:
                results[i] = fut.result()
            except Exception as e:  # noqa: BLE001
                results[i] = f"ERROR: {e}"
    return results


def chat_batch_vllm(
    llm,
    messages_list: list[list[dict]],
    *,
    temperature: float,
    max_tokens: int,
    seeds: list[int] | None = None,
) -> list[str]:
    """Run many chats through a pre-loaded vLLM model in one batched call.

    Used by the local Llama sanitizer and the local Llama judge.
    """
    from vllm import SamplingParams

    if seeds is not None:
        sampling = [
            SamplingParams(temperature=temperature, max_tokens=max_tokens, seed=s)
            for s in seeds
        ]
    else:
        sampling = SamplingParams(temperature=temperature, max_tokens=max_tokens)
    outputs = llm.chat(messages_list, sampling_params=sampling, use_tqdm=True)
    return [o.outputs[0].text.strip() if o.outputs else "" for o in outputs]
