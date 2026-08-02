from __future__ import annotations

import re
from typing import Any

import json_repair


_TAGGED_JSON = re.compile(r"<json>(.*?)</json>", re.DOTALL)
_JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)


def parse_json_object(output: str) -> dict[str, Any]:
    """Accept Grox's legacy tags, Markdown fences, or a plain JSON object."""

    tagged = _TAGGED_JSON.search(output)
    candidate = tagged.group(1) if tagged else output
    candidate = candidate.strip()
    if candidate.startswith("```json"):
        candidate = candidate[7:]
    elif candidate.startswith("```"):
        candidate = candidate[3:]
    if candidate.endswith("```"):
        candidate = candidate[:-3]
    object_match = _JSON_OBJECT.search(candidate)
    if object_match:
        candidate = object_match.group(0)
    parsed = json_repair.loads(candidate)
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected a JSON object, got: {output}")
    return parsed
