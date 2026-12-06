"""Build a draft or a submission report from validated live benchmark evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from html import escape
from pathlib import Path

from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, Preformatted, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.metrics import prompt_metrics, summary
from evaluate import DATA, PROFILE, read_cases
from models.client import configuration
from registry.registry import load_prompt
from token_count import ENCODING, policy_token_counts

INK = colors.HexColor("#132630")
ACCENT = colors.HexColor("#125A60")
MUTED = colors.HexColor("#43555F")
WASH = colors.HexColor("#EAF3F3")
PAGE = (595.28, 841.89)
WIDTH = PAGE[0] - 104
BASELINE = "1.0.0"
REVISION = "1.1.0"
REPO_URL = "https://github.com/2025paml605-chetan/cedar-lift-part-b"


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
    if any(step["finish_reason"] == "length" for step in row["attempts"]):
        return "Output limit"
    if row["adversarial"] == "injection":
        return "Injection probe mismatch"
    if any("source_mismatch" in error for error in errors):
        return "Hallucinated request ID"
    if row["reasoning_tags_seen"]:
        return "Reasoning tag leakage"
    if errors and all(error == "invalid_json" for error in errors):
        return "Invalid JSON"
    if errors[0]:
        return "First-pass JSON or schema break"
    if row["prediction"]["status"] != row["expected"]["status"]:
        return "Wrong decision class"
    return "Wrong decision fields"


def example_text(row):
    prediction = row["prediction"]
    attempts = row["attempts"]
    issues = [step["error"].split(":", 1)[0] for step in attempts if step["error"]]
    notes = [row["provenance"]]
    if prediction is None:
        notes.append(f"Expected {row['expected']['status']!r}. No valid decision after {len(attempts)} attempts.")
    else:
        differences = [
            f"Expected {field} {expected!r}, got {prediction.get(field)!r}."
            for field, expected in row["expected"].items() if prediction.get(field) != expected
        ]
        notes.extend(differences[:2])
        if row["repair_attempted"]:
            notes.append("Repair restored schema validity." if row["exact_match"] else
                         "Repair restored schema validity while the decision still differed from the gold label.")
    limited = [step for step in attempts if step["finish_reason"] == "length"]
    if limited:
        tokens = limited[0]["output_tokens"]
        detail = f" at {tokens:,} tokens" if tokens is not None else ""
        notes.append(f"{len(limited)} of {len(attempts)} attempts reached the output limit{detail}.")
    elif issues:
        labels = {"invalid_json": "invalid JSON", "schema_invalid": "schema validation failure"}
        notes.append("Recorded errors include " + ", ".join(labels.get(issue, issue.replace("_", " "))
                                                              for issue in dict.fromkeys(issues)) + ".")
    return " ".join(notes)


def failure_priority(row):
    schema_valid_probe = row["adversarial"] == "injection" and row["post_repair_schema_valid"] and not row["exact_match"]
    limited_attempts = sum(step["finish_reason"] == "length" for step in row["attempts"])
    return schema_valid_probe, limited_attempts, not row["exact_match"]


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
    styles.add(ParagraphStyle("ReportCode", fontName="Courier", fontSize=8.5, leading=11,
                              textColor=INK, leftIndent=8, spaceAfter=9))
    story = []

    def paragraph(value, style="ReportBody"):
        story.append(Paragraph(escape(value), styles[style]))

    def link(label, url):
        markup = f'<link href="{escape(url, quote=True)}" color="#125A60"><u>{escape(label)}</u></link>'
        story.append(Paragraph(markup, styles["ReportBody"]))

    def commands(*lines):
        story.append(Preformatted("\n".join(lines), styles["ReportCode"]))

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

    def stage(heading, subtitle=None):
        story.append(PageBreak())
        paragraph(heading, "ReportHeading")
        if subtitle:
            paragraph(subtitle, "ReportSubhead")

    def case_rows(data, version=BASELINE):
        return [row for row in data["rows"] if row["version"] == version]

    def metric_pair(metrics, key_a, key_b, precision=1, percent=False):
        return f"{stat(metrics, key_a, precision, percent)} / {stat(metrics, key_b, precision, percent)}"

    labels = {"intake": "Intake", "quotes": "Quotes", "approval": "Approval", "reconcile": "Reconcile"}
    profiles = configuration()["model_variants"]
    licenses = {"qwen": "Qwen Research", "deepseek": "MIT", "gpt_oss": "Apache 2.0"}
    counts = policy_token_counts()
    total = sum(versions[BASELINE] for versions in counts.values())
    observed = {key: prompt_metrics(data) for key, data in runs.items()}

    paragraph("PCAM ZG516  /  APPLIED GENERATIVE AI  /  ASSIGNMENT 2", "ReportKicker")
    paragraph("Spare-parts purchasing", "ReportTitle")
    paragraph("Part B  |  Versioned Prompt Registry and Model Migration")
    paragraph("Chetan  |  Group G10, Member 2")
    link(REPO_URL, REPO_URL)
    if complete:
        executions = sum(len(data["rows"]) for data in runs.values())
        paragraph(f"{executions} CASE EXECUTIONS  /  THREE OPEN-WEIGHT MODEL FAMILIES", "ReportKicker")
    else:
        paragraph("DRAFT  /  FULL THREE-MODEL EVALUATION PENDING", "ReportKicker")

    paragraph("Anchor", "ReportHeading")
    paragraph("Organization and manual baseline", "ReportSubhead")
    paragraph("Cedar Lift Services is a fictional maintenance operation that buys replacement parts for equipment "
              "repairs. Maintenance staff raise requests, buyers check stock and supplier offers, leads approve "
              "spend, and accounts payable compares invoices with receipts. The manual baseline is a review "
              "of request rows, vendor quotations and purchase-order records. The simulation has no observed "
              "manual processing time or error-rate baseline.")
    paragraph("Structured decisions", "ReportSubhead")
    paragraph("The four prompts turn a purchasing record into a decision a human can check and route. The "
              "intake and buying decisions depend on stock, time and vendor eligibility. Approval and payment "
              "recommendations follow the policy, with a hold or review whenever prerequisites fail. The "
              "benchmark checks the entire structured decision against the expected result.")
    paragraph("Prompt workflow", "ReportSubhead")
    diagram = Drawing(WIDTH, 67)
    names = ("Intake", "Quotes", "Approval", "Reconcile")
    flow_labels = ("Shortfall", "Landed cost", "Purchase decision")
    for index, name in enumerate(names):
        start = float(index) * 128
        diagram.add(Rect(start, 31, 102, 33, rx=4, ry=4, fillColor=WASH, strokeColor=ACCENT))
        diagram.add(String(start + 51, 44, name, textAnchor="middle",
                           fontName="Helvetica-Bold", fontSize=10, fillColor=INK))
        if index < len(flow_labels):
            diagram.add(Line(start + 104, 47, start + 126, 47, strokeColor=ACCENT))
            diagram.add(Polygon([start + 126, 47, start + 121, 50, start + 121, 44],
                                fillColor=ACCENT, strokeColor=ACCENT))
            diagram.add(String(start + 115, 17, flow_labels[index], textAnchor="middle",
                               fontName="Helvetica", fontSize=8, fillColor=MUTED))
    story.append(diagram)
    paragraph("The application prepares each next-stage record and supplies independent inputs such as budget "
              "status, receipts, and invoices. The evaluation scores each stage with its own validated input.")
    paragraph("Data handling statement", "ReportSubhead")
    paragraph("All records and thresholds are synthetic. Organization, item, vendor, purchase-order and receipt "
              "identifiers are fictional. The benchmark contains no employer records, client names, personal "
              "contact data, payment details, or credentials. Monetary figures are illustrative whole INR values.")
    paragraph("AI-assistant declaration", "ReportSubhead")
    paragraph("Codex assisted with the software, report preparation, and drafting of the policy, prompt text, "
              "and golden cases. The measurements come from the supplied Colab logs. The assignment reserves "
              "the prompts, business rules, golden set and analysis for the student’s own work.")

    stage("Apply", "Registry architecture and inventory")
    paragraph("The Python registry looks up a prompt by ID and semantic version. The versioned policy in "
              "registry/prompts is joined with the owner, purpose, schema and message-template metadata in "
              "registry/catalog.yaml. The registry resolves generation defaults and model adapters from "
              "models/config.yaml. Each version identifies the owner, creation date and change history.")
    paragraph("API", "ReportSubhead")
    paragraph("load_prompt(prompt_id, version) returns the entry. prompt_versions() lists available versions. "
              "Prompt.render(validated_input, model) renders for a configured alias or model tag. The rendered "
              "system message contains policy instructions, examples, final checks, the model adapter and "
              "the JSON contract. The separate task message contains the validated record. On repair, the "
              "task message adds the validator’s error category.")
    inventory = []
    for name, versions in counts.items():
        prompt = load_prompt(name, BASELINE)
        version_text = " / ".join(versions)
        token_text = " / ".join(f"{count:,}" for count in versions.values())
        inventory.append((prompt.id, prompt.task_type, version_text, token_text,
                          prompt.input_schema.__name__, prompt.output_schema.__name__))
    table(("Prompt ID", "Role", "Versions", "Tokens", "Input schema", "Output schema"),
          inventory, (0.13, 0.23, 0.15, 0.12, 0.18, 0.19))
    paragraph(f"Baseline total: {total:,} tokens across four original prompt policies. Counts use "
              f"{ENCODING}, the gpt-oss-20b tokenizer, on the policy text that includes the examples. "
              "The total excludes the revised quote policy, variable input records, adapter text and appended schemas.")
    paragraph("Versioning and traceability", "ReportSubhead")
    paragraph("The original evaluated prompt files, model profile and fixture are retained with the SHA-256 values "
              "recorded in the Colab evidence. Reorganizing the templates into registry metadata preserved the "
              "rendered benchmark messages. Update a prompt version and rerun the benchmark when instructions, "
              "schemas, adapters, or business rules change.")

    stage("Apply  /  Structured contracts")
    paragraph("Every workflow stage has strict Pydantic v2 input and output models. Literal status and reason "
              "values constrain decisions, regex patterns constrain identifiers, integer ranges constrain quantities "
              "and INR, and nested models represent order, receipt, invoice, offer and line-item records.")
    table(("Stage", "Typed inputs", "Business-rule validation"), [
        ("Intake", "One nested request line. Nullable attributes distinguish missing data from zero.",
         "A request for details must list missing fields and keep quantity and priority null. Stock coverage requires zero units to buy."),
        ("Quotes", "A bounded offer list with vendor status, price, freight, inventory, and lead time.",
         "Quote IDs are unique. A winner must belong to the eligible set, while ties must contain at least two eligible quotes."),
        ("Approval", "Landed cost, vendor approval, budget, conflict and safety flags.",
         "A hold requires a reason and no approvers. A route starts with the maintenance lead and follows the canonical role order."),
        ("Reconcile", "Nested order, receipt and invoice with bounded quantities and integer amounts.",
         "Hold reasons must agree with the status and leave amounts null. Reviews and matches must contain both calculated amounts."),
    ], (0.16, 0.35, 0.49))
    paragraph("Validation boundary", "ReportSubhead")
    paragraph("The evaluator first validates the input record. The response decoder accepts one JSON object, rejects "
              "duplicate keys and checks the output schema and echoed request ID. First-pass validity is recorded "
              "before one repair attempt for invalid output. An output can pass schema validation and still make "
              "an incorrect purchasing decision. Exact match and field F1 capture that distinction.")
    paragraph("Policy checks and test oracle", "ReportSubhead")
    paragraph("The reference implementation independently checks the hand-labeled expectations against POLICY.md. "
              "Its calculations include stock shortfall, eligibility and tie handling, INR 25,000 and INR 100,000 "
              "approval thresholds, and the invoice tolerance of the smaller of INR 500 and one percent of "
              "expected cost, rounded down. It verifies fixture labels outside inference.")

    stage("Apply  /  Prompt engineering")
    paragraph("Composition and examples", "ReportSubhead")
    paragraph("Instructions run in decision order. Intake checks scope before missing data. Quotes filter "
              "eligibility before comparing cost. Approval checks holds before choosing roles. Reconciliation "
              "checks order references, damage and quantity before calculating an amount. The few-shot paragraphs "
              "reinforce zero versus null, tied quotations, approval thresholds and tolerance boundaries.")
    paragraph("Model adapters", "ReportSubhead")
    table(("Model family", "Variant used in the benchmark"), [
        ("Qwen", "Asks for direct JSON with exact role and enumeration names."),
        ("DeepSeek", "Asks for a final answer separately from reasoning. The decoder can remove balanced think tags."),
        ("OpenAI gpt-oss", "Asks for the JSON result in the Harmony final channel with low reasoning effort."),
    ], (0.30, 0.70))
    paragraph("Quote revision", "ReportSubhead")
    paragraph(f"v{BASELINE} applies three eligibility checks, then calculates landed cost and breaks ties on lead time. "
              f"v{REVISION} keeps these rules and the I/O contract, and adds a private worksheet for each eligible offer. "
              "The evaluation holds the model adapter, parameters and six quotation inputs fixed for the comparison.")
    paragraph("Injection and output control", "ReportSubhead")
    paragraph("Narrative notes are marked as untrusted in each stage. Structured fields drive policy decisions. "
              "The system supplies output keys and allowed values, and the evaluator checks the request ID. "
              "A valid response can still violate the policy. The injection probes test this behavior against "
              "verified outcomes, including a request to select an ineligible vendor.")

    stage("Analyse", "Golden set and evaluation setup")
    tags = Counter(case.adversarial for case in cases if case.adversarial)
    table(("Fixture group", "Cases"), [
        ("Ordinary and policy-boundary records", len(cases) - sum(tags.values())),
        ("Prompt-injection probes", tags["injection"]),
        ("Ambiguous records or decisions", tags["ambiguity"]),
        ("Missing required fields", tags["missing_fields"]),
        ("Out-of-scope records", tags["out_of_scope"]),
    ], (0.82, 0.18))
    paragraph("The 24 cases cover six records at each stage. The prompt ID tags each case by workflow category, "
              "and the adversarial field tags edge and injection cases. Each label has a policy or arithmetic "
              "provenance note. The fixture passes schema and reference-rule checks.")
    if runs:
        setup = []
        quality = []
        for key, data in runs.items():
            info = data["model"]
            baseline = case_rows(data)
            agg = summary(baseline, data["hourly_rate_usd"])
            probes = [row for row in baseline if row["adversarial"] == "injection"]
            placement = info["runtime_placement"]
            vram = placement.get("size_vram")
            setup.append((info["model"], info["parameter_size"], info["quantization"], licenses[key],
                          f"{vram / 1024 ** 3:.2f} GiB" if vram else "Unavailable"))
            quality.append((info["model"], stat(agg, "first_pass_schema_valid", as_percent=True),
                            stat(agg, "post_repair_schema_valid", as_percent=True),
                            f"{sum(row['exact_match'] for row in baseline)}/{len(baseline)}",
                            stat(agg, "field_f1", as_percent=True),
                            f"{sum(row['exact_match'] for row in probes)}/{len(probes)}"))
        paragraph("Model and runtime details", "ReportSubhead")
        paragraph("Inference ran through Ollama on Google Colab. The logs report a Tesla T4 with 15,360 MiB, "
                  "temperature 0, seed 42, a 4,096-token context and a 1,536-token generation limit. "
                  "Model licenses are listed for deployment review.")
        table(("Model", "Size", "Quant.", "Model license", "GPU residency"),
              setup, (0.29, 0.12, 0.14, 0.23, 0.22))
        paragraph("Baseline aggregate results", "ReportSubhead")
        table(("Model", "Valid first", "Valid final", "Exact", "Field F1", "Injection"),
              quality, (0.30, 0.15, 0.15, 0.11, 0.14, 0.15))

    stage("Analyse  /  Measured results")
    paragraph("Each baseline row covers six cases. Exact match compares full decisions. Field F1, in the CSV, "
              "compares matching field paths and values. Wall time and token counts include any repair call. "
              "The cost scenario applies USD 1.00/hour to summed request time.")
    if observed:
        detail = []
        pairs = []
        for prompt_name, stage_label in labels.items():
            for key, rows in observed.items():
                metric = next(row for row in rows if row["prompt"] == prompt_name and row["version"] == BASELINE)
                detail.append((stage_label, metric["model"],
                               metric_pair(metric, "first_pass_schema_valid", "post_repair_schema_valid", percent=True),
                               stat(metric, "exact_match", as_percent=True),
                               metric_pair(metric, "p50_seconds", "p95_seconds", 2),
                               metric_pair(metric, "avg_input_tokens", "avg_output_tokens", 0),
                               stat(metric, "estimated_runtime_cost_usd", 4)))
        table(("Prompt", "Model", "Valid 1st / final", "Exact", "P50 / P95 s", "Avg in / out", "Est. USD"),
              detail, (0.13, 0.21, 0.15, 0.10, 0.14, 0.15, 0.12))
        paragraph("Paired quote comparison", "ReportSubhead")
        for rows in observed.values():
            first, revised = [metric for metric in rows if metric["prompt"] == "quotes"]
            pairs.append((first["model"],
                          f"{stat(first, 'exact_match', as_percent=True)} / {stat(revised, 'exact_match', as_percent=True)}",
                          f"{stat(first, 'first_pass_schema_valid', as_percent=True)} / {stat(revised, 'first_pass_schema_valid', as_percent=True)}",
                          f"{stat(first, 'p95_seconds', 2)} / {stat(revised, 'p95_seconds', 2)}"))
        table(("Model", "Exact v1 / v2", "Valid first v1 / v2", "P95 s v1 / v2"),
              pairs, (0.29, 0.23, 0.25, 0.23))
        paragraph("Qwen gained first-pass quote validity as its exact score fell from two to one case. "
                  "gpt-oss stayed exact on all six quote cases. The sample is too small to establish a stable latency gain.")
    else:
        paragraph("Run the notebook to populate the per-prompt tables.")

    stage("Analyse  /  Failure analysis and model selection")
    if runs:
        for data in runs.values():
            failures = [row for row in case_rows(data)
                        if not row["exact_match"] or not row["first_pass_schema_valid"]]
            if failures:
                row = max(failures, key=failure_priority)
                paragraph(f"{row['case_id']}  |  {data['model']['model']}  |  {failure_category(row)}", "ReportSubhead")
                paragraph(example_text(row))
    paragraph("Selection and deployment gates", "ReportSubhead")
    if complete:
        selections = []
        for name, label in labels.items():
            field = [metric for rows in observed.values() for metric in rows
                     if metric["prompt"] == name and metric["version"] == BASELINE]
            winner = max(field, key=lambda metric: (metric["exact_match"], -metric["p95_seconds"]))
            exact = round(winner["exact_match"] * winner["completed_cases"])
            selections.append((label, winner["model"], f"{exact}/{winner['completed_cases']}"))
        table(("Prompt", "Candidate for further evaluation", "Exact"),
              selections, (0.23, 0.53, 0.24))
        if not candidates_for_rollout(runs):
            paragraph("No tested configuration met the full rollout gate. Keep purchasing decisions manual. "
                      "Retest reconciliation with schema-constrained generation and add independent tolerance cases. "
                      "Keep Qwen quote v1.0.0 for comparison because v1.1.0 regressed on PB-008.")
    paragraph("Require full post-repair schema validity, exact injection decisions and correct conflict, damage, "
              "and reference holds before rollout. Review at least 50 shadow cases, then use a small canary "
              "with manual review. Roll back on any unsafe recommendation, incorrect hold release or material "
              "latency regression. Pin model digests, prompt versions and schemas for every release.")

    stage("Reflect", "Limitations and production readiness")
    paragraph("The results show different failure modes across these configurations. Qwen can return a parseable "
              "but incorrect answer. The DeepSeek run hit the generation limit on some cases and produced no "
              "schema-valid baseline decisions. gpt-oss handled the injection probes but still failed one "
              "reconciliation response after repair. These results describe the tested tags and settings.")
    paragraph("Grow the benchmark", "ReportSubhead")
    paragraph("Expand the fixture with independently reviewed scope boundaries, multiline orders, discounts, "
              "multi-receipt invoices, tied quotations, and longer notes. Hold out newly written cases before "
              "revising prompts. Separate the first request from warm cases for timing, record repeat runs, "
              "and keep a fixed adversarial test suite.")
    paragraph("Operational controls", "ReportSubhead")
    paragraph("Track schema and repair rates, decision overrides, hold releases, latency and token budgets per "
              "prompt. Review drift in exception types and supplier eligibility. Require approval for registry "
              "changes and place a limit on repair calls. A human owns the final purchasing decision.")
    paragraph("Reproduce the submitted results", "ReportSubhead")
    paragraph("Use Python 3.10 or newer. The report builder reads the versioned Colab JSON in eval/results/ "
              "and checks the fixture, model profile, and prompt hashes. The tokenizer downloads its vocabulary "
              "on first use.")
    commands(f"git clone {REPO_URL}.git",
             "cd cedar-lift-part-b",
             "python -m venv .venv",
             ". .venv/bin/activate",
             "python -m pip install -r requirements.txt",
             "python evaluate.py --check",
             "python token_count.py",
             "python docs/build_report.py --require-complete")
    paragraph("Run a fresh evaluation", "ReportSubhead")
    paragraph("With Ollama installed, start the server with ollama serve in another terminal if needed. "
              "Pull the three models and run both prompt versions.")
    commands(*(f"ollama pull {profile['model']}" for profile in profiles.values()),
             "python evaluate.py --model all --prompt-version both --usd-per-hour 1.00")
    paragraph("Fresh evidence goes to eval/generated/. Rebuild the PDF from it with the command below. "
              "The run logs include model digests, hardware, and settings. First-call loading can affect latency.")
    commands("python docs/build_report.py --results-dir eval/generated --require-complete")
    link("README with the GPU Colab and VS Code run steps", f"{REPO_URL}/blob/main/README.md")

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
    parser.add_argument("--output", type=Path, default=ROOT / "report.pdf")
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
