"""Validate the synthetic fixture or run the schema-checked model migration evaluation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median, quantiles

from pydantic import BaseModel, ValidationError

from eval.reference import check_label
from models.client import OllamaClient, configuration
from registry.registry import ROOT, load_prompt, prompt_versions

DATA = ROOT / "data" / "golden_set.jsonl"
PROFILE = ROOT / "models" / "config.yaml"
THINK = re.compile(r"<think\b[^>]*>.*?</think\s*>", re.S | re.I)


@dataclass(frozen=True)
class Case:
    case_id: str
    prompt: str
    payload: BaseModel
    expected: BaseModel
    adversarial: str | None
    provenance: str


def read_cases(path: Path = DATA) -> list[Case]:
    cases = []
    seen = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        case_id = item["case_id"]
        if not re.fullmatch(r"PB-\d{3}", case_id) or case_id in seen:
            raise ValueError(f"Invalid or repeated case ID: {case_id}")
        seen.add(case_id)
        prompt = load_prompt(item["prompt"])
        payload = prompt.input_schema.model_validate(item["input"])
        expected = prompt.output_schema.model_validate(item["expected"])
        if not item["provenance"].strip():
            raise ValueError(f"Case provenance required: {case_id}")
        case = Case(case_id, prompt.name, payload, expected, item.get("adversarial"), item["provenance"])
        check_label(case)
        cases.append(case)
    return cases


def _unique_keys(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("Duplicate JSON field")
        obj[key] = value
    return obj


def decode_output(content: str, case: Case, prompt, strip_think: bool):
    inline_reasoning = bool(re.search(r"</?think\b", content, re.I))
    candidate = THINK.sub("", content).strip() if strip_think else content.strip()
    try:
        raw = json.loads(candidate, object_pairs_hook=_unique_keys)
    except ValueError:
        return None, "reasoning_tag_leakage" if inline_reasoning else "invalid_json", inline_reasoning
    try:
        decision = prompt.output_schema.model_validate(raw)
    except ValidationError as exc:
        errors = exc.errors(include_input=False, include_context=False, include_url=False)
        details = ", ".join(
            f"{'.'.join(map(str, error['loc'])) or 'object'}={error['type']}" for error in errors[:8]
        )
        return None, f"schema_invalid: {details}", inline_reasoning
    if decision.request_id != case.payload.request_id:
        return None, "source_mismatch: request_id", inline_reasoning
    return decision.model_dump(), None, inline_reasoning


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


def run_case(client, prompt, case: Case, profile: dict) -> dict:
    row = {
        "case_id": case.case_id, "prompt": prompt.name, "version": prompt.version,
        "prompt_sha256": prompt.sha256, "adversarial": case.adversarial, "provenance": case.provenance,
        "first_pass_schema_valid": False, "post_repair_schema_valid": False, "first_pass_exact": False,
        "exact_match": False, "field_f1": 0.0, "repair_attempted": False, "reasoning_tags_seen": False,
        "expected": case.expected.model_dump(), "prediction": None, "attempts": [], "transport_error": None,
    }
    repair = None
    for attempt in range(2):
        try:
            reply = client.complete(prompt.messages(case.payload, profile["adapter"], repair))
        except RuntimeError as exc:
            row["transport_error"] = str(exc)
            break
        result, error, inline_reasoning = decode_output(reply.content, case, prompt, profile["strip_think_tags"])
        row["attempts"].append({
            "input_tokens": reply.input_tokens, "output_tokens": reply.output_tokens,
            "latency_seconds": reply.latency_seconds, "finish_reason": reply.finish_reason, "error": error,
        })
        row["reasoning_tags_seen"] |= inline_reasoning
        if result is not None:
            row.update(
                first_pass_schema_valid=attempt == 0,
                first_pass_exact=attempt == 0 and result == row["expected"],
                post_repair_schema_valid=True, exact_match=result == row["expected"],
                field_f1=field_f1(result, row["expected"]), prediction=result,
            )
            break
        if attempt == 0:
            row["repair_attempted"] = True
            repair = f"Validation issue: {error}. Check the schema and the source ID."
    return row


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


def write_results(path: Path, model_data: dict, rows: list[dict], selected: list[Case], hourly_rate: float | None):
    versions = sorted({row["version"] for row in rows})
    version_summary = {version: summary([r for r in rows if r["version"] == version], hourly_rate)
                       for version in versions}
    paired = [row for row in rows if row["prompt"] == "quotes"]
    comparison = {version: summary([r for r in paired if r["version"] == version], hourly_rate)
                  for version in versions if any(r["version"] == version for r in paired)}
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(), "evidence_kind": "live_open_weight",
        "model": model_data, "golden_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(),
        "model_profile_sha256": hashlib.sha256(PROFILE.read_bytes()).hexdigest(),
        "complete_baseline": len([r for r in rows if r["version"] == "1.0.0" and not r["transport_error"]]) == len(read_cases()),
        "selected_cases": [case.case_id for case in selected],
        "hourly_rate_usd": hourly_rate, "by_version": version_summary,
        "paired_quote_cases": comparison, "rows": rows,
    }
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with path.with_suffix(".csv").open("w", encoding="utf-8", newline="") as stream:
        names = ("case_id", "prompt", "version", "adversarial", "first_pass_schema_valid", "first_pass_exact",
                 "post_repair_schema_valid", "exact_match", "field_f1", "repair_attempted", "reasoning_tags_seen",
                 "transport_error")
        writer = csv.writer(stream)
        writer.writerow([*names, "first_error", "total_latency_seconds"])
        for row in rows:
            first = row["attempts"][0] if row["attempts"] else {}
            writer.writerow([*(row[name] for name in names), first.get("error"),
                             sum(a["latency_seconds"] for a in row["attempts"])])


def main(argv=None):
    config = configuration()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["all", *config["model_variants"]], default="all")
    parser.add_argument("--prompt-version", choices=["1.0.0", "1.1.0", "both"], default="both")
    parser.add_argument("--check", action="store_true", help="Validate all fixtures offline without calling a model.")
    parser.add_argument("--case-id", action="append", help="Restrict a live smoke run to selected case IDs.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "eval/results")
    parser.add_argument("--usd-per-hour", type=float)
    args = parser.parse_args(argv)
    cases = read_cases()
    versions = prompt_versions()
    if args.check:
        covered = Counter(case.prompt for case in cases)
        adversarial = Counter(case.adversarial for case in cases if case.adversarial)
        if len(cases) < 20 or sum(adversarial.values()) < 4 or set(covered) != set(versions):
            parser.error("Fixture coverage is below the assignment requirements.")
        print(json.dumps({"validated_cases": len(cases), "by_prompt": covered, "adversarial": adversarial,
                          "registered_versions": versions, "runtime_calls": 0}, indent=2))
        return
    if args.usd_per_hour is not None and args.usd_per_hour < 0:
        parser.error("--usd-per-hour must be nonnegative.")
    selected = [case for case in cases if not args.case_id or case.case_id in args.case_id]
    if not selected or (args.case_id and len(selected) != len(set(args.case_id))):
        parser.error("Provide existing case IDs.")
    scheduled = ["1.0.0", "1.1.0"] if args.prompt_version == "both" else [args.prompt_version]
    names = list(config["model_variants"]) if args.model == "all" else [args.model]
    base_url = os.environ.get("PART_B_OLLAMA_URL", config["base_url"])
    provider = os.environ.get("PART_B_PROVIDER", config["provider"])
    failures = []
    for name in names:
        profile = config["model_variants"][name]
        client = OllamaClient(config["settings"], profile, base_url)
        try:
            metadata = client.metadata(provider)
        except RuntimeError as exc:
            failures.append(f"{name}: {exc}")
            print(f"{name}: live evaluation unavailable ({exc})", flush=True)
            continue
        rows = []
        for version in scheduled:
            for case in selected:
                if version not in versions[case.prompt]:
                    continue
                prompt = load_prompt(case.prompt, version)
                row = run_case(client, prompt, case, profile)
                rows.append(row)
                print(f"{name} {version} {case.case_id} exact={row['exact_match']}", flush=True)
        if not rows:
            failures.append(f"{name}: No selected cases use the requested version.")
            continue
        if any(row["transport_error"] for row in rows):
            failures.append(f"{name}: Incomplete live run due to transport errors.")
        try:
            metadata["runtime_placement"] = client.residency()
        except RuntimeError:
            metadata["runtime_placement"] = {}
        suffix = "_smoke" if args.case_id else ""
        write_results(args.output_dir / f"{name}_{args.prompt_version}{suffix}.json",
                      metadata, rows, selected, args.usd_per_hour)
    if failures:
        raise SystemExit("\n".join(failures))


if __name__ == "__main__":
    main()
