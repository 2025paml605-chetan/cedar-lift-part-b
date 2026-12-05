"""Score structured decisions and summarize prompt-level benchmark results."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import mean, median, quantiles


def _fields(value, key=""):
    if isinstance(value, dict):
        return {(subkey, item) for name, child in value.items()
                for subkey, item in _fields(child, f"{key}.{name}" if key else name)}
    if isinstance(value, list):
        if not value:
            return {(key, "[]")}
        return {(subkey, item) for index, child in enumerate(value)
                for subkey, item in _fields(child, f"{key}[{index}]")}
    return {(key, json.dumps(value, ensure_ascii=False))}


def field_f1(prediction: dict | None, gold: dict) -> float:
    if prediction is None:
        return 0.0
    predicted, expected = _fields(prediction), _fields(gold)
    return 2 * len(predicted & expected) / (len(predicted) + len(expected))


def summary(rows: list[dict], hourly_rate: float | None) -> dict:
    completed = [row for row in rows if row["attempts"] and not row["transport_error"]]
    latencies = [sum(step["latency_seconds"] for step in row["attempts"]) for row in completed]
    attempts = [step for row in completed for step in row["attempts"]]
    tokens_complete = bool(attempts) and all(
        step["input_tokens"] is not None and step["output_tokens"] is not None for step in attempts
    )
    result = {
        "cases": len(rows), "completed_cases": len(completed),
        "transport_errors": len(rows) - len(completed),
        "repair_attempts": sum(row["repair_attempted"] for row in completed),
        "inline_reasoning_cases": sum(row["reasoning_tags_seen"] for row in completed),
        "p50_seconds": median(latencies) if latencies else None,
        "p95_seconds": quantiles(latencies, n=100, method="inclusive")[94] if len(latencies) > 1 else (
            latencies[0] if latencies else None
        ),
        "input_tokens": sum(step["input_tokens"] for step in attempts) if tokens_complete else None,
        "output_tokens": sum(step["output_tokens"] for step in attempts) if tokens_complete else None,
        "estimated_runtime_cost_usd": hourly_rate * sum(latencies) / 3600 if hourly_rate is not None and completed else None,
    }
    for name in ("first_pass_schema_valid", "first_pass_exact", "post_repair_schema_valid", "exact_match", "field_f1"):
        result[name] = mean(row[name] for row in completed) if completed else None
    return result


def prompt_metrics(record: dict) -> list[dict]:
    groups = {}
    for row in record["rows"]:
        groups.setdefault((row["prompt"], row["version"]), []).append(row)
    results = []
    for (prompt, version), rows in groups.items():
        metrics = summary(rows, record["hourly_rate_usd"])
        count = metrics["completed_cases"]
        averages = {}
        for name in ("input_tokens", "output_tokens"):
            total = metrics[name]
            averages[f"avg_{name}"] = total / count if total is not None and count else None
        results.append({"model": record["model"]["model"], "prompt": prompt, "version": version,
                        **metrics, **averages})
    return results


def write_prompt_summary(record: dict, output: Path) -> None:
    rows = prompt_metrics(record)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
