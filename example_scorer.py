"""
Example: score a list of tech stacks using the LLM chain.

Run:
    DEEPSEEK_API_KEY=sk-...  python example_scorer.py
    OPENAI_API_KEY=sk-...    python example_scorer.py
    python example_scorer.py          # no key — shows graceful fallback message
"""

import json
import logging

from llm_chain import call_chain

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

ITEMS = [
    {"id": "a", "text": "Hono.js + TypeScript + Drizzle ORM + pgvector + Docker"},
    {"id": "b", "text": "jQuery + PHP + MySQL, deployed on shared hosting"},
    {"id": "c", "text": "FastAPI + PostgreSQL + Redis + Docker, deployed on VPS"},
    {"id": "d", "text": "Spring Boot + Kafka + Kubernetes + Prometheus"},
]

SYSTEM = (
    "You are a technical evaluator. Score each item 0-100 based on "
    "how modern, scalable, and production-ready the described tech stack is. "
    "Return ONLY valid JSON."
)

USER = f"""Score these tech stacks:

{json.dumps(ITEMS, indent=2)}

Return a JSON array where each element has exactly these keys:
- id: copied verbatim from input
- score: integer 0-100
- reason: one sentence, max 120 characters
"""

result = call_chain(
    system=SYSTEM,
    user=USER,
)

if result is None:
    print("No LLM provider available.")
    print("Set DEEPSEEK_API_KEY or OPENAI_API_KEY and re-run.")
else:
    items = result if isinstance(result, list) else next(
        (v for v in result.values() if isinstance(v, list)), []
    )
    for item in items:
        print(f"[{item['id']}] {item['score']:3d}/100  {item['reason']}")
