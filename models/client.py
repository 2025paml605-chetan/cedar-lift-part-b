"""Call the configured open-weight Ollama models and collect runtime metadata."""

from __future__ import annotations

import json
import os
import subprocess
import time
from dataclasses import dataclass
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, build_opener, ProxyHandler

import yaml

from registry.registry import ROOT


def configuration():
    return yaml.safe_load((ROOT / "models/config.yaml").read_text(encoding="utf-8"))


@dataclass(frozen=True)
class Reply:
    content: str
    input_tokens: int | None
    output_tokens: int | None
    latency_seconds: float
    finish_reason: str | None


class OllamaClient:
    def __init__(self, settings: dict, profile: dict, base_url: str) -> None:
        url = urlsplit(base_url)
        if url.scheme not in {"http", "https"} or not url.hostname or url.username or url.password:
            raise ValueError("Supply an Ollama HTTP(S) server URL without embedded credentials.")
        self.base = base_url.rstrip("/")
        self.profile = profile
        self.settings = settings
        self.opener = build_opener(ProxyHandler({}))

    def _api(self, path, payload=None):
        body = json.dumps(payload).encode() if payload is not None else None
        headers = {"Content-Type": "application/json"}
        token = os.environ.get("PART_B_OLLAMA_TOKEN")
        if token:
            headers["Authorization"] = f"Bearer {token}"
        request = Request(self.base + path, data=body, headers=headers)
        try:
            with self.opener.open(request, timeout=self.settings["timeout_seconds"]) as response:
                return json.load(response)
        except HTTPError as exc:
            # API responses can include server internals. Report the status only.
            raise RuntimeError(f"Ollama HTTP {exc.code} at {path}") from exc
        except (OSError, URLError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Ollama request failed at {path}: {type(exc).__name__}") from exc

    def metadata(self, provider: str) -> dict:
        tag = self.profile["model"]
        details = self._api("/api/show", {"model": tag}).get("details", {})
        listed = self._api("/api/tags").get("models", [])
        item = next((record for record in listed if record.get("name") == tag), {})
        try:
            gpu = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                capture_output=True, text=True, check=True, timeout=8,
            ).stdout.strip().splitlines()
        except (OSError, subprocess.SubprocessError):
            gpu = []
        return {
            "provider": provider, "model": tag, "family": self.profile["family"], "digest": item.get("digest"),
            "quantization": details.get("quantization_level"), "parameter_size": details.get("parameter_size"),
            "ollama_version": self._api("/api/version").get("version"),
            "visible_gpu": gpu, "cpu_count": os.cpu_count(), "generation_settings": self.settings,
            "reasoning_mode": self.profile.get("think"),
        }

    def complete(self, messages: list[dict[str, str]]) -> Reply:
        options = {key: self.settings[key] for key in ("temperature", "seed", "num_ctx", "num_predict")}
        request = {"model": self.profile["model"], "messages": messages, "stream": False, "options": options}
        if "think" in self.profile:
            request["think"] = self.profile["think"]
        start = time.perf_counter()
        result = self._api("/api/chat", request)
        return Reply(
            result.get("message", {}).get("content", ""),
            result.get("prompt_eval_count"), result.get("eval_count"),
            time.perf_counter() - start, result.get("done_reason"),
        )

    def residency(self) -> dict:
        item = next(
            (record for record in self._api("/api/ps").get("models", []) if record.get("name") == self.profile["model"]),
            {},
        )
        return {key: item.get(key) for key in ("size", "size_vram", "context_length")}
