"""Load named prompt versions and bind them to their declared I/O schemas."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import yaml
from pydantic import BaseModel

from schemas.contracts import CONTRACTS

ROOT = Path(__file__).resolve().parents[1]
PROMPTS = ROOT / "registry" / "prompts"
CATALOG = ROOT / "registry" / "catalog.yaml"
MODEL_CONFIG = ROOT / "models" / "config.yaml"
VERSION = re.compile(r"\d+\.\d+\.\d+\Z")


@dataclass(frozen=True)
class Prompt:
    name: str
    version: str
    changelog: str
    system: str
    sha256: str
    owner: str
    description: str
    task_type: str
    created_at: str
    template: dict[str, str]
    example_marker: str
    model_variants: dict
    default_params: dict

    @property
    def id(self):
        return self.name

    @property
    def input_schema(self):
        return CONTRACTS[self.name][0]

    @property
    def output_schema(self):
        return CONTRACTS[self.name][1]

    def messages(self, payload: BaseModel, variant: str, repair: str | None = None) -> list[dict[str, str]]:
        record = self.input_schema.model_validate(payload)
        paragraphs = self.system.split("\n\n")
        example_index = next(i for i, part in enumerate(paragraphs) if part.startswith(self.example_marker))
        system = self.template["system"].format(
            policy="\n\n".join(paragraphs[:example_index]), few_shots=paragraphs[example_index],
            final_checks="\n\n".join(paragraphs[example_index + 1:]), adapter=variant,
            output_json_schema=json.dumps(self.output_schema.model_json_schema(), separators=(",", ":"), ensure_ascii=False),
        )
        user = self.template["task"].format(record_json=record.model_dump_json())
        if repair is not None:
            user += self.template["repair"].format(validation_issue=repair)
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    def render(self, payload: BaseModel, model: str, repair: str | None = None) -> list[dict[str, str]]:
        """Render typed input with a configured model alias or tag."""
        variants = self.model_variants
        profile = variants.get(model) or next((item for item in variants.values() if item["model"] == model), None)
        if profile is None:
            raise ValueError(f"Model is not registered for {self.name}: {model}")
        return self.messages(payload, profile["adapter"], repair)


def load_prompt(name: str, version: str = "1.0.0") -> Prompt:
    if name not in CONTRACTS or not VERSION.fullmatch(version):
        raise ValueError(f"Unknown prompt or invalid version: {name} {version}")
    path = PROMPTS / f"{name}.v{version}.yaml"
    raw = path.read_bytes()
    data = yaml.safe_load(raw)
    if (data.get("name"), data.get("version")) != (name, version):
        raise ValueError(f"Prompt identity differs from its filename: {path.name}")
    if not all(isinstance(data.get(key), str) and data[key].strip() for key in ("system", "changelog")):
        raise ValueError(f"Missing policy text or changelog in {path.name}")
    catalog = yaml.safe_load(CATALOG.read_text(encoding="utf-8"))
    entry = catalog["prompts"][name]
    input_contract, output_contract = CONTRACTS[name]
    schema_ids = [f"{contract.__module__}.{contract.__name__}" for contract in (input_contract, output_contract)]
    if schema_ids != [entry["input_schema"], entry["output_schema"]]:
        raise ValueError(f"Registry metadata has incorrect schema names for {name}")
    if sum(part.startswith(entry["example_marker"]) for part in data["system"].split("\n\n")) != 1:
        raise ValueError(f"Expected one few-shot section in {path.name}")
    model_config = yaml.safe_load(MODEL_CONFIG.read_text(encoding="utf-8"))
    return Prompt(name, version, data["changelog"], data["system"], hashlib.sha256(raw).hexdigest(),
                  catalog["owner"], entry["description"], entry["task_type"], catalog["created_at"],
                  catalog["template"], entry["example_marker"], model_config["model_variants"], model_config["settings"])


def prompt_versions() -> dict[str, list[str]]:
    versions = {name: [] for name in CONTRACTS}
    for path in sorted(PROMPTS.glob("*.yaml")):
        name, version = path.stem.split(".v", 1)
        load_prompt(name, version)
        versions[name].append(version)
    return versions
