# llm-intake-pipeline

DeepSeek → OpenAI fallback chain for structured JSON output from LLMs.

Extracted from production use in [Octery](https://octery.com) (B2B AI intake SaaS) and a personal job-search pipeline. Both systems use DeepSeek as primary with OpenAI as hot standby.

## What it does

- Tries DeepSeek first (cheaper, ~$0.01/1K tokens), falls back to OpenAI automatically
- Forces `response_format: json_object` — no freeform text leaking through
- Strips markdown fences, handles loosely embedded JSON
- Returns `None` cleanly when no key is set — caller decides the fallback (template, default, skip)
- ~120 lines, one dependency (`requests`)

## Quick start

```bash
pip install requests

# Set one or both — DeepSeek is tried first
export DEEPSEEK_API_KEY=sk-...
export OPENAI_API_KEY=sk-...

python example_scorer.py
```

## Usage

```python
from llm_chain import call_chain

result = call_chain(
    system="You are a JSON-only evaluator.",
    user='Rate this: "FastAPI + pgvector + Docker". Return {"score": <int>, "reason": "<str>"}',
    schema_keys=["score", "reason"],
)

if result:
    print(result["score"], result["reason"])
else:
    # No key in env, or provider failed — use your own fallback
    result = {"score": 50, "reason": "could not evaluate"}
```

## Class API

```python
from llm_chain import LLMChain

chain = LLMChain(temperature=0.1, timeout=30)
result = chain.call(system=..., user=..., schema_keys=["score"])
```

## Provider chain

| Priority | Provider | Model | Env var |
|----------|----------|-------|---------|
| 1 | DeepSeek | `deepseek-flash` | `DEEPSEEK_API_KEY` |
| 2 | OpenAI | `gpt-4o-mini` | `OPENAI_API_KEY` |

Add more providers by editing `PROVIDERS` in `llm_chain.py` — any OpenAI-compatible API works.

## Stack

Python 3.10+ · `requests` · works with any OpenAI-compatible endpoint
