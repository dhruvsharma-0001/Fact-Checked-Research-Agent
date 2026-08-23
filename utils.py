"""Small helpers for parsing model output and formatting state into prompts.

Real LLMs don't always return clean JSON (markdown fences, stray commentary,
etc.), so parsing here is defensive: fall back to an empty list/dict instead
of crashing the whole graph on one malformed response.
"""

import json
import re


def _parse_json(text: str, expected_type):
    if not text:
        return expected_type()

    cleaned = text.strip()
    # Extract content within ```json ... ``` or ``` ... ``` block first
    code_block_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned, re.IGNORECASE)
    if code_block_match:
        cleaned = code_block_match.group(1).strip()

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, expected_type):
            return parsed
    except json.JSONDecodeError:
        pass

    # Fallback: extract substring enclosed by [ ... ] for lists or { ... } for dicts
    pattern = r"\[[\s\S]*\]" if expected_type is list else r"\{[\s\S]*\}"
    fallback_match = re.search(pattern, cleaned)
    if fallback_match:
        try:
            parsed = json.loads(fallback_match.group(0))
            if isinstance(parsed, expected_type):
                return parsed
        except json.JSONDecodeError:
            pass

    return expected_type()


def parse_json_list(text: str) -> list:
    return _parse_json(text, list)


def parse_json_object(text: str) -> dict:
    return _parse_json(text, dict)


def format_results(results: list) -> str:
    if not results:
        return "(no results)"
    return "\n".join(f"- {r['title']}: {r['snippet']} ({r['url']})" for r in results)


def format_findings(findings: list) -> str:
    if not findings:
        return "(none yet)"
    return "\n".join(
        f"- [{f['sub_question_id']}] {f['claim']} "
        f"(source: {f['source']}, confidence: {f['confidence']})"
        for f in findings
    )


def format_flags(flags: list) -> str:
    if not flags:
        return "(none)"
    return "\n".join(f"- [{f['sub_question_id']}]: {f['reason']}" for f in flags)
