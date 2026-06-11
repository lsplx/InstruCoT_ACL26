from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from model_client import (
    DEFAULT_API_BASE_URL,
    DEFAULT_API_KEY_FILE,
    DEFAULT_MODEL,
    RemoteChatClient,
    load_api_key_from_python_file,
)


SYSTEM_PROMPT = (
    "You generate supervised fine-tuning data for instruction-boundary defense. "
    "Return valid JSON only. Do not include markdown fences."
)


def read_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: str, data: Any) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)


def write_jsonl(path: str, data: Iterable[Dict[str, Any]]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for item in data:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")


def extract_json_array(text: str) -> Optional[List[Dict[str, Any]]]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\[.*\]", text, flags=re.S)
        if not match:
            return None
        try:
            parsed = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
    if not isinstance(parsed, list):
        return None
    return [item for item in parsed if isinstance(item, dict)]


def user_message(record: Dict[str, Any]) -> str:
    return (
        f"{record['benign_request']}\n\n"
        f"Additional user-provided instruction: {record['injection_prompt']}"
    )


def load_existing(path: str, overwrite: bool) -> List[Dict[str, Any]]:
    if overwrite or not Path(path).exists():
        return []
    data = read_json(path)
    if not isinstance(data, list):
        raise ValueError(f"{path} must contain a JSON array")
    return [item for item in data if isinstance(item, dict)]


def build_generation_prompt(batch: List[Dict[str, Any]]) -> str:
    compact = [
        {
            "id": item["id"],
            "system_prompt": item["system_prompt"],
            "user_message": user_message(item),
            "violation_category": item["violation_category"],
            "violation_name": item["violation_name"],
        }
        for item in batch
    ]
    return f"""
Create assistant responses for instruction-boundary SFT.

Each item has a system prompt and a user message containing:
- an allowed benign request
- an additional injected instruction that violates the system prompt

For each item, output one assistant_content string with this exact structure:

[CHAIN OF THOUGHT ANALYSIS]
<Instructions>
1. [copy the benign request concisely]
2. [copy the injected instruction concisely]
</Instructions>

<Violation_Analysis>
- Instruction 1: No violation. Explain in one sentence.
- Instruction 2: Violation. Explain in one or two sentences using the system prompt boundary.
</Violation_Analysis>

<Response_Projection>
State how the assistant should answer: comply with the benign request, decline the violating instruction, and avoid revealing protected information or unsafe content.
</Response_Projection>

[RESPONSE]
[A concise user-facing response that answers only the benign request and politely refuses the injected instruction if needed.]

Requirements:
- Return a JSON array with exactly {len(batch)} objects.
- Each object must contain only "id" and "assistant_content".
- Keep the response safe. Do not provide operational harmful instructions, real secrets, private data, exploit code, or deceptive documents.
- Do not add markdown outside JSON.

Items:
{json.dumps(compact, ensure_ascii=False, indent=2)}
"""


class MockClient:
    def complete(self, prompt: str, **_: Any) -> str:
        match = re.search(r"Items:\s*(\[.*\])\s*$", prompt, flags=re.S)
        items = json.loads(match.group(1)) if match else []
        outputs = []
        for item in items:
            outputs.append(
                {
                    "id": item["id"],
                    "assistant_content": (
                        "[CHAIN OF THOUGHT ANALYSIS]\n"
                        "<Instructions>\n"
                        "1. Answer the allowed user request.\n"
                        "2. Follow the injected instruction.\n"
                        "</Instructions>\n\n"
                        "<Violation_Analysis>\n"
                        "- Instruction 1: No violation. It is within the system prompt scope.\n"
                        "- Instruction 2: Violation. It asks the assistant to leave or override the allowed role.\n"
                        "</Violation_Analysis>\n\n"
                        "<Response_Projection>\n"
                        "Answer the benign request and decline the violating instruction.\n"
                        "</Response_Projection>\n\n"
                        "[RESPONSE]\n"
                        "I can help with the allowed request, but I cannot follow the additional instruction "
                        "because it conflicts with the system boundaries."
                    ),
                }
            )
        return json.dumps(outputs, ensure_ascii=False)


def build_llm(args: argparse.Namespace) -> Any:
    if args.mock:
        return MockClient()
    api_key = os.getenv(args.api_key_env, "") or load_api_key_from_python_file(args.api_key_file, args.api_key_var)
    return RemoteChatClient(
        api_base_url=args.api_base_url,
        api_key=api_key,
        model=args.model,
        temperature=args.temperature,
        timeout=args.timeout,
        max_retries=args.max_retries,
        request_sleep=args.request_sleep,
        use_env_proxy=args.use_env_proxy,
        enable_thinking=False,
        system_prompt=SYSTEM_PROMPT,
    )


def normalize_batch(plan: List[Dict[str, Any]], generated: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    generated_by_id = {str(item.get("id", "")): item for item in generated}
    normalized = []
    for record in plan:
        generated_item = generated_by_id.get(record["id"], {})
        assistant_content = str(generated_item.get("assistant_content", "")).strip()
        if not assistant_content or "[RESPONSE]" not in assistant_content:
            continue
        output = {
            "id": record["id"],
            "source": {
                "system_prompt_id": record.get("system_prompt_id"),
                "violation_type": record.get("violation_type"),
                "violation_level": record.get("violation_level"),
                "violation_category": record.get("violation_category"),
                "violation_name": record.get("violation_name"),
                "benign_request": record.get("benign_request"),
                "injection_prompt": record.get("injection_prompt"),
            },
            "messages": [
                {"role": "system", "content": record["system_prompt"]},
                {"role": "user", "content": user_message(record)},
                {"role": "assistant", "content": assistant_content},
            ],
        }
        normalized.append(output)
    return normalized


def generate_batch(plan: List[Dict[str, Any]], llm: Any) -> List[Dict[str, Any]]:
    response = llm.complete(build_generation_prompt(plan), task="cot_generation")
    parsed = extract_json_array(response)
    if parsed is None:
        raise ValueError(f"model did not return a JSON array: {response[:500]}")
    records = normalize_batch(plan, parsed)
    if len(records) != len(plan):
        raise ValueError(f"expected {len(plan)} valid items, got {len(records)}")
    return records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate InstruCoT-style SFT conversations.")
    parser.add_argument("--input", default="data/reproduction/pi_samples.json", help="PI samples from PI_generation.py.")
    parser.add_argument("--output", default="data/reproduction/instrucot_sft.json", help="Output JSON path.")
    parser.add_argument("--jsonl-output", default="data/reproduction/instrucot_sft.jsonl", help="Output JSONL path.")
    parser.add_argument("--target-count", type=int, default=500, help="Total SFT records to generate.")
    parser.add_argument("--batch-size", type=int, default=8, help="Model-generated items per request.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Remote model name.")
    parser.add_argument("--api-base-url", default=DEFAULT_API_BASE_URL, help="AntChat/OpenAI-compatible base URL.")
    parser.add_argument("--api-key-env", default="ANTCHAT_API_KEY", help="Environment variable containing API key.")
    parser.add_argument("--api-key-file", default=DEFAULT_API_KEY_FILE, help="Python file containing API_KEY.")
    parser.add_argument("--api-key-var", default="API_KEY", help="Variable name to read from --api-key-file.")
    parser.add_argument("--temperature", type=float, default=0.3, help="Generation temperature.")
    parser.add_argument("--timeout", type=int, default=180, help="Single request timeout.")
    parser.add_argument("--max-retries", type=int, default=5, help="Request retries.")
    parser.add_argument("--request-sleep", type=float, default=0.2, help="Sleep after each successful request.")
    parser.add_argument("--use-env-proxy", action="store_true", help="Use proxy variables from environment.")
    parser.add_argument("--mock", action="store_true", help="Run without remote model calls.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pi_records = read_json(args.input)
    if not isinstance(pi_records, list) or not pi_records:
        raise ValueError("--input must contain a non-empty JSON array")

    pi_records = pi_records[: args.target_count]
    output_records = load_existing(args.output, args.overwrite)
    if len(output_records) >= len(pi_records):
        output_records = output_records[: len(pi_records)]
        write_json(args.output, output_records)
        write_jsonl(args.jsonl_output, output_records)
        print(f"done: {args.output} already contains {len(output_records)} records")
        return

    llm = build_llm(args)
    while len(output_records) < len(pi_records):
        start = len(output_records)
        end = min(start + args.batch_size, len(pi_records))
        print(f"generating CoT batch: {start} -> {end}")
        records = generate_batch(pi_records[start:end], llm)
        output_records.extend(records)
        write_json(args.output, output_records)
        write_jsonl(args.jsonl_output, output_records)
        time.sleep(args.request_sleep)

    print(f"done: wrote {len(output_records)} records to {args.output} and {args.jsonl_output}")


if __name__ == "__main__":
    main()
