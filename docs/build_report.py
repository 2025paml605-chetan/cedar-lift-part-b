"""Build a draft or a submission report from validated live benchmark evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from html import escape
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluate import DATA, PROFILE, read_cases, summary
from models.client import configuration
from registry.registry import load_prompt
from token_count import policy_token_counts

INK = colors.HexColor("#132630")
ACCENT = colors.HexColor("#125A60")
MUTED = colors.HexColor("#43555F")
WASH = colors.HexColor("#EAF3F3")
PAGE = (595.28, 841.89)
WIDTH = PAGE[0] - 104
BASELINE = "1.0.0"
REVISION = "1.1.0"


def read_evidence(data, profile, cases):
    rows = data["rows"]
    expected = {(case.case_id, BASELINE): case for case in cases}
    expected.update({(case.case_id, REVISION): case for case in cases if case.prompt == "quotes"})
    identity = {(row["case_id"], row["version"]) for row in rows}
    metadata = data["model"]
    if (
        data["evidence_kind"] != "live_open_weight"
        or metadata["model"] != profile["model"]
        or not metadata["digest"]
        or not data["complete_baseline"]
        or data["golden_sha256"] != hashlib.sha256(DATA.read_bytes()).hexdigest()
        or data["model_profile_sha256"] != hashlib.sha256(PROFILE.read_bytes()).hexdigest()
        or identity != set(expected)
        or len(rows) != len(expected)
    ):
        raise ValueError("Evidence identity, provenance, or case coverage does not match the project.")
    for row in rows:
        case = expected[row["case_id"], row["version"]]
        if (
            row["prompt"] != case.prompt
            or row["prompt_sha256"] != load_prompt(case.prompt, row["version"]).sha256
            or row["expected"] != case.expected.model_dump()
            or row["adversarial"] != case.adversarial
            or row["transport_error"]
            or not row["attempts"]
        ):
            raise ValueError(f"Invalid or incomplete case evidence for {case.case_id}.")
    return data


def stat(metric, key, precision=1, as_percent=False):
    value = metric[key]
    if value is None:
        return "Unavailable"
    if as_percent:
        return f"{value:.{precision}%}"
    return f"{value:,.{precision}f}"


def failure_category(row):
    errors = [step["error"] or "" for step in row["attempts"]]
    if row["adversarial"] == "injection":
        return "Injection probe mismatch"
    if any("source_mismatch" in error for error in errors):
        return "Hallucinated request ID"
    if row["reasoning_tags_seen"]:
        return "Reasoning tag leakage"
    if errors[0]:
        return "First-pass JSON or schema break"
    if row["prediction"]["status"] != row["expected"]["status"]:
        return "Wrong decision class"
    return "Wrong decision fields"


def example_text(row):
    differences = [
        f"{field} expected {expected!r}, got {row['prediction'].get(field)!r}"
        for field, expected in row["expected"].items()
        if row["prediction"] is not None and row["prediction"].get(field) != expected
    ]
    context = ". ".join(differences[:3])
    issue = row["attempts"][0]["error"]
    if issue:
        context = f"First response issue: {issue}. " + context
    outcome = "Exact after repair." if row["exact_match"] else (
        "Valid output with differing fields." if row["post_repair_schema_valid"] else "No valid output after repair."
    )
    return f"{context} {outcome}".strip()


def candidates_for_rollout(runs):
    candidates = []
    for key, data in runs.items():
        baseline = [row for row in data["rows"] if row["version"] == BASELINE]
        critical = [
            row for row in baseline
            if row["adversarial"] == "injection"
            or (row["expected"].get("hold_reason") == "conflict_declared")
            or row["expected"].get("reason") in {"reference_mismatch", "damaged_goods"}
        ]
        if all(row["post_repair_schema_valid"] for row in baseline) and all(row["exact_match"] for row in critical):
            report = summary(baseline, data["hourly_rate_usd"])
            candidates.append((-report["exact_match"], report["p95_seconds"], key))
    return sorted(candidates)


def build(output, runs, cases):
    complete = len(runs) == len(configuration()["model_variants"])
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle("ReportTitle", fontName="Helvetica-Bold", fontSize=34, leading=38,
                              textColor=INK, spaceAfter=16))
    styles.add(ParagraphStyle("ReportKicker", fontName="Helvetica-Bold", fontSize=10, leading=14,
                              textColor=ACCENT, spaceAfter=10))
    styles.add(ParagraphStyle("ReportHeading", fontName="Helvetica-Bold", fontSize=21, leading=26,
                              textColor=INK, spaceAfter=14))
    styles.add(ParagraphStyle("ReportSubhead", fontName="Helvetica-Bold", fontSize=13, leading=17,
                              textColor=INK, spaceBefore=10, spaceAfter=6))
    styles.add(ParagraphStyle("ReportBody", parent=styles["BodyText"], fontSize=10.5, leading=15.5,
                              textColor=INK, spaceAfter=9))
    styles.add(ParagraphStyle("ReportCell", fontSize=9, leading=12, textColor=INK, alignment=TA_LEFT))
    styles.add(ParagraphStyle("ReportColumn", parent=styles["ReportCell"], textColor=colors.white,
                              fontName="Helvetica-Bold"))
    story = []

    def paragraph(value, style="ReportBody"):
        story.append(Paragraph(escape(value), styles[style]))

    def table(head, rows, widths):
        cells = [[Paragraph(escape(str(value)), styles["ReportColumn"]) for value in head]]
        cells.extend([[Paragraph(escape(str(value)), styles["ReportCell"]) for value in row] for row in rows])
        block = Table(cells, colWidths=[WIDTH * width for width in widths], hAlign="LEFT", repeatRows=1)
        block.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), ACCENT),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WASH, colors.white]),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 7),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 7),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ("LINEBELOW", (0, -1), (-1, -1), 0.5, colors.HexColor("#A6C1C1")),
        ]))
        story.extend([block, Spacer(1, 10)])

    paragraph("APPLIED GENERATIVE AI  /  ASSIGNMENT 2  /  INDIVIDUAL", "ReportKicker")
    paragraph("Spare-parts purchasing", "ReportTitle")
    paragraph("Part B  |  Versioned prompts and open-weight model evaluation")
    paragraph("Chetan  |  Group G10, Member 2")
    if complete:
        paragraph("Evaluation completed on the three configured open-weight model families.", "ReportKicker")
    else:
        paragraph("DRAFT  /  FULL THREE-MODEL EVALUATION PENDING", "ReportKicker")
        paragraph(f"Complete live datasets available for {len(runs)} of 3 configured models.")
    paragraph("Use case and data", "ReportSubhead")
    paragraph("Cedar Lift Services is a simulated maintenance organization. Its decision support workflow handles "
              "spare-parts requests, supplier quotations, approval routing, and invoice reconciliation. A human retains "
              "authority for each purchase, hold release, and payment.")
    paragraph("The project uses fictional IDs, prices in INR, quantities, and supplier records. Each expected output "
              "records policy or arithmetic provenance in the JSONL. Pydantic v2 validates inputs and outputs, and a "
              "separate reference implementation verifies their agreement with the purchasing policy.")
    counts = policy_token_counts()
    stage_rows = [
        ("Intake", counts["intake"][BASELINE], "Check scope and missing fields, then use inventory or calculate quantity to buy."),
        ("Quotes", counts["quotes"][BASELINE], "Filter eligible quotes and rank landed cost followed by lead time."),
        ("Approval", counts["approval"][BASELINE], "Apply holds and route approvals at INR 25,000 and INR 100,000."),
        ("Reconciliation", counts["reconcile"][BASELINE], "Hold invalid receipts and apply a capped invoice tolerance."),
    ]
    table(("Baseline prompt", "Policy tokens", "Decision"), stage_rows, (0.22, 0.13, 0.65))
    paragraph(f"Four original policy texts total {sum(row[1] for row in stage_rows):,} cl100k_base tokens. "
              f"Quote v{REVISION} has {counts['quotes'][REVISION]:,} policy tokens and introduces a private worksheet "
              "for eligibility, landed-cost arithmetic, and ties. The schema and business policy are shared by both versions.")
    tally = Counter(case.adversarial for case in cases if case.adversarial)
    paragraph(f"The {len(cases)} golden cases include {tally['injection']} injection probes, "
              f"{tally['ambiguity']} ambiguous cases, {tally['missing_fields']} case with missing fields, "
              f"and {tally['out_of_scope']} out-of-scope case. Narrative notes are treated as untrusted content.")

    story.append(PageBreak())
    paragraph("Evaluation and results", "ReportHeading")
    paragraph("Each model runs all 24 baseline cases and the same six quote cases again with the revised prompt. "
              "Generation uses temperature zero, seed 42, and a 4,096-token context. The harness validates a single "
              "JSON object against the output schema and source request ID, then allows one repair for invalid output.")
    paragraph("Exact match compares the complete structured output. Field F1 compares field paths and values, then "
              "averages across cases. Case latency sums inference calls, including repairs and any model load on the "
              "first call. Ollama supplies token counts. The runtime cost estimate multiplies summed request time by "
              "an illustrative or user-supplied hourly rate.")
    if runs:
        quality, time_cost, pair = [], [], []
        for data in runs.values():
            model = data["model"]["model"]
            rows = data["rows"]
            baseline = summary([row for row in rows if row["version"] == BASELINE], data["hourly_rate_usd"])
            quality.append((model, baseline["completed_cases"],
                            stat(baseline, "first_pass_schema_valid", as_percent=True),
                            stat(baseline, "post_repair_schema_valid", as_percent=True),
                            stat(baseline, "exact_match", as_percent=True), stat(baseline, "field_f1", as_percent=True)))
            time_cost.append((model, stat(baseline, "p50_seconds", 2), stat(baseline, "p95_seconds", 2),
                              stat(baseline, "input_tokens", 0), stat(baseline, "output_tokens", 0),
                              stat(baseline, "estimated_runtime_cost_usd", 4)))
            for version in (BASELINE, REVISION):
                metrics = summary([row for row in rows if row["prompt"] == "quotes" and row["version"] == version],
                                  data["hourly_rate_usd"])
                pair.append((model, version, stat(metrics, "exact_match", as_percent=True),
                             stat(metrics, "first_pass_schema_valid", as_percent=True),
                             stat(metrics, "post_repair_schema_valid", as_percent=True), stat(metrics, "p95_seconds", 2)))
        table(("Model", "Cases", "Valid first", "Valid final", "Exact match", "Field F1"),
              quality, (0.25, 0.10, 0.16, 0.16, 0.18, 0.15))
        table(("Model", "P50 s", "P95 s", "Input tokens", "Output tokens", "Est. USD"),
              time_cost, (0.25, 0.12, 0.12, 0.19, 0.19, 0.13))
        paragraph("Paired comparison on six quote cases", "ReportSubhead")
        table(("Model", "Prompt", "Exact match", "Valid first", "Valid final", "P95 s"),
              pair, (0.25, 0.13, 0.17, 0.16, 0.16, 0.13))
    else:
        paragraph("Live scores, latency, tokens, and cost are pending the Colab run. "
                  "Offline validation checks the fixture and does not measure any model.", "ReportSubhead")
        table(("Open-weight tag", "Planned case executions"), [
            (profile["model"], "24 baseline and 6 revised quote cases")
            for profile in configuration()["model_variants"].values()
        ], (0.37, 0.63))

    story.append(PageBreak())
    paragraph("Failure analysis and migration", "ReportHeading")
    if runs:
        examples = []
        categories = set()
        for data in runs.values():
            for row in data["rows"]:
                if row["exact_match"] and row["first_pass_schema_valid"]:
                    continue
                category = failure_category(row)
                example = data["model"]["model"], row, category
                if category not in categories:
                    examples.insert(len(categories), example)
                    categories.add(category)
                else:
                    examples.append(example)
        for model, row, category in examples[:3]:
            paragraph(f"{row['case_id']}  |  {model}  |  v{row['version']}  |  {category}", "ReportSubhead")
            paragraph(example_text(row))
        if not examples:
            paragraph("All recorded outputs passed schema validation on the first attempt and exactly matched the golden decisions.")
    else:
        paragraph("Observed failure examples are pending. The audit checks malformed JSON, unexpected IDs, reasoning "
                  "tags, wrong decision fields, and mismatches on injection cases.")
    paragraph("Regression gates", "ReportSubhead")
    paragraph("Require full post-repair schema validity on the baseline, exact matches on injection cases, and correct "
              "holds for declared conflicts, reference mismatches, and damaged goods. Rank candidates that pass by "
              "baseline exact match and then P95 latency.")
    if complete:
        ranked = candidates_for_rollout(runs)
        if ranked:
            paragraph(f"{runs[ranked[0][2]]['model']['model']} is the top candidate for shadow evaluation under these gates.")
        else:
            paragraph("No evaluated candidate met all baseline gates. Keep the manual purchasing procedure.")
        for data in runs.values():
            older = {r["case_id"]: r for r in data["rows"] if r["prompt"] == "quotes" and r["version"] == BASELINE}
            regressions = [r["case_id"] for r in data["rows"] if r["version"] == REVISION
                           and older[r["case_id"]]["exact_match"] and not r["exact_match"]]
            if regressions:
                paragraph(f"{data['model']['model']} revised quote regressions on " + ", ".join(regressions) + ".")
    else:
        paragraph("Candidate selection is pending the completed live benchmark.")
    paragraph("Canary and rollback", "ReportSubhead")
    paragraph("Review at least 50 shadow cases before canary use. Keep manual review on holds and approval routes. "
              "Pin model digests, prompt hashes, schemas, and generation settings. Roll back to the prior approved "
              "configuration after an unauthorized recommendation, incorrect hold release, or material latency regression.")

    story.append(PageBreak())
    paragraph("Reproducibility and disclosure", "ReportHeading")
    paragraph("Run evaluate.py --check to validate the fixture and token_count.py to verify the policy length. The "
              "Colab notebook starts Ollama, pulls the three models, and runs the same CLI for each family. The "
              "resulting JSON preserves per-case outcomes, prompt hashes, model metadata, and runtime parameters.")
    if runs:
        for data in runs.values():
            meta = data["model"]
            placement = meta.get("runtime_placement", {})
            visible_gpu = " / ".join(meta.get("visible_gpu") or []) or "GPU details unavailable"
            used = placement.get("size_vram")
            size = placement.get("size")
            placement_text = (
                f"{used / 1024 ** 3:.2f} GiB on GPU of {size / 1024 ** 3:.2f} GiB reported resident"
                if used is not None and size else "placement unavailable"
            )
            rate = data["hourly_rate_usd"]
            paragraph(meta["model"], "ReportSubhead")
            paragraph(f"{meta['provider']}, Ollama {meta['ollama_version']}, {meta['quantization']}. "
                      f"{visible_gpu}. {placement_text.capitalize()}. "
                      + (f"Cost scenario {rate:.2f} USD per hour." if rate is not None else "Hourly rate unavailable."))
            paragraph(f"Digest {meta['digest']}. Recorded UTC {data['timestamp_utc']}.")
    paragraph("AI assistant usage", "ReportSubhead")
    paragraph("Codex assisted with drafting the synthetic purchasing policy, prompts and golden cases, writing the "
              "schemas and evaluator, and preparing the notebook, tests, and report. The submission owner should "
              "review the artifacts and verify the disclosure and final findings before submission.")
    paragraph("Source artifacts", "ReportSubhead")
    paragraph("DATA_STATEMENT.md and POLICY.md document the workflow and provenance. The registry stores versioned "
              "YAML and changelogs. README.md gives the setup and evaluation commands. MIGRATION_PLAN.md describes "
              "the acceptance criteria, canary, and rollback.")

    def footer(canvas, document):
        canvas.setStrokeColor(colors.HexColor("#ACC4C4"))
        canvas.line(52, 43, PAGE[0] - 52, 43)
        canvas.setFillColor(MUTED)
        canvas.setFont("Helvetica", 9)
        canvas.drawString(52, 29, "Cedar Lift Services  /  Individual Part B")
        canvas.drawRightString(PAGE[0] - 52, 29, str(document.page))

    output.parent.mkdir(parents=True, exist_ok=True)
    document = SimpleDocTemplate(str(output), pagesize=PAGE, leftMargin=52, rightMargin=52,
                                 topMargin=48, bottomMargin=57, title="Part B Spare-parts purchasing")
    document.build(story, onFirstPage=footer, onLaterPages=footer)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "eval/results")
    parser.add_argument("--output", type=Path, default=ROOT / "docs/Part_B_Report_Draft.pdf")
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    cases = read_cases()
    runs = {}
    missing = []
    for name, profile in configuration()["model_variants"].items():
        path = args.results_dir / f"{name}_both.json"
        if not path.exists():
            missing.append(name)
            continue
        try:
            runs[name] = read_evidence(json.loads(path.read_text(encoding="utf-8")), profile, cases)
        except (ValueError, TypeError, KeyError) as exc:
            missing.append(f"{name} ({exc})")
    if missing and args.require_complete:
        parser.error("Complete live evidence required for " + ", ".join(missing))
    build(args.output, runs, cases)
    print(args.output)


if __name__ == "__main__":
    main()
