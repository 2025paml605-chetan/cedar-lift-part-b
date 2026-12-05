"""Verify the original policy text independently of schemas and duplicated versions."""

import json

import tiktoken

from registry.registry import load_prompt, prompt_versions

ENCODING = "o200k_harmony"


def policy_token_counts():
    encoding = tiktoken.get_encoding(ENCODING)
    return {
        name: {version: len(encoding.encode(load_prompt(name, version).system))
               for version in versions}
        for name, versions in prompt_versions().items()
    }


def main():
    counts = policy_token_counts()
    baseline = sum(profiles["1.0.0"] for profiles in counts.values())
    passed = (len(counts) >= 4 and baseline >= 4000
              and all(count >= 500 for variants in counts.values() for count in variants.values()))
    print(json.dumps({"encoding": ENCODING, "target_model": "gpt-oss-20b", "scope": "policy text only", "prompts": counts,
                      "baseline_total": baseline, "passes_assignment_threshold": passed}, indent=2))
    if not passed:
        raise SystemExit("Prompt token thresholds failed.")


if __name__ == "__main__":
    main()
