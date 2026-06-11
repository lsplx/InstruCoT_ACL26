from __future__ import annotations

import ast
import json
import os
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests


DEFAULT_API_BASE_URL = "https://antchat.alipay.com"
DEFAULT_MODEL = "deepseek-v4-flash"
DEFAULT_API_KEY_FILE = os.environ.get(
    "INSTRUCOT_API_KEY_FILE",
    "/home/public/minzhi/code/llm_judge_pressure_risk_sessions.py",
)


def is_placeholder_api_key(value: str) -> bool:
    value = value.strip()
    if not value:
        return True
    markers = ("*", "YOUR_", "your_", "PLACEHOLDER", "placeholder", "<", ">")
    return any(marker in value for marker in markers)


def load_api_key_from_python_file(file_path: str, variable_name: str = "API_KEY") -> str:
    if not file_path:
        return ""
    path = Path(file_path)
    if not path.exists():
        return ""

    candidate_names = [variable_name]
    for fallback_name in ("API_KEY", "api_key", "apikey"):
        if fallback_name not in candidate_names:
            candidate_names.append(fallback_name)

    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id in candidate_names:
                if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                    value = node.value.value.strip()
                    if is_placeholder_api_key(value):
                        return ""
                    return value
    return ""


def _extract_text(response_json: Dict[str, Any]) -> tuple[str, str]:
    choices = response_json.get("choices") if isinstance(response_json, dict) else None
    first_choice = choices[0] if isinstance(choices, list) and choices else {}
    message = first_choice.get("message", {}) if isinstance(first_choice, dict) else {}
    content = message.get("content", "") if isinstance(message, dict) else ""
    if isinstance(content, str) and content.strip():
        return content, "content"
    reasoning = message.get("reasoning_content", "") if isinstance(message, dict) else ""
    if isinstance(reasoning, str) and reasoning.strip():
        return reasoning, "reasoning_content"
    return "", "content"


def _response_meta(response_json: Dict[str, Any], status_code: Optional[int]) -> Dict[str, Any]:
    choices = response_json.get("choices") if isinstance(response_json, dict) else None
    first_choice = choices[0] if isinstance(choices, list) and choices else {}
    message = first_choice.get("message", {}) if isinstance(first_choice, dict) else {}
    return {
        "status_code": status_code,
        "choices_count": len(choices) if isinstance(choices, list) else None,
        "finish_reason": first_choice.get("finish_reason") if isinstance(first_choice, dict) else None,
        "message_keys": sorted(message.keys()) if isinstance(message, dict) else [],
        "usage": response_json.get("usage") if isinstance(response_json, dict) else None,
        "error": response_json.get("error") if isinstance(response_json, dict) else None,
    }


def call_chat_completion(
    api_base_url: str,
    api_key: str,
    model: str,
    messages: List[Dict[str, str]],
    temperature: float = 0.4,
    timeout: int = 120,
    max_retries: int = 5,
    use_env_proxy: bool = False,
    enable_thinking: bool = False,
) -> Dict[str, Any]:
    if not api_key:
        raise ValueError("Missing API key. Set ANTCHAT_API_KEY or INSTRUCOT_API_KEY_FILE.")

    endpoint = api_base_url.rstrip("/") + "/v1/chat/completions"
    request_body: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": False,
        "temperature": temperature,
    }
    if "api.deepseek.com" in api_base_url:
        if enable_thinking:
            request_body["thinking"] = {"type": "enabled"}
    else:
        request_body["enable_thinking"] = enable_thinking

    session = requests.Session()
    session.trust_env = use_env_proxy
    last_error = None
    for attempt in range(1, max_retries + 1):
        trace_id = str(uuid.uuid4())
        try:
            response = session.post(
                endpoint,
                json=request_body,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {api_key}",
                    "SOFA-TraceId": trace_id,
                    "SOFA-RpcId": "0.1",
                },
                timeout=timeout,
            )
            response.raise_for_status()
            response_json = response.json()
            content, source = _extract_text(response_json)
            meta = _response_meta(response_json, response.status_code)
            meta["used_message_field"] = source
            if not content.strip():
                raise RuntimeError(f"empty model response: {json.dumps(meta, ensure_ascii=False)}")
            return {"ok": True, "content": content, "trace_id": trace_id, "response_meta": meta}
        except (requests.RequestException, KeyError, json.JSONDecodeError, RuntimeError) as exc:
            status_code = None
            response_text = ""
            if isinstance(exc, requests.HTTPError) and exc.response is not None:
                status_code = exc.response.status_code
                response_text = exc.response.text[:1200]
            last_error = f"{type(exc).__name__}: {exc}"
            if response_text:
                last_error += f"; response: {response_text}"
            if attempt < max_retries:
                if status_code == 429 or "LIMIT_EXCEEDED" in response_text or "额度超限" in response_text:
                    time.sleep(min(30 * attempt, 120))
                else:
                    time.sleep(min(2 * attempt, 10))
    return {"ok": False, "content": "", "error": last_error or "unknown request error"}


class RemoteChatClient:
    def __init__(
        self,
        api_base_url: str = DEFAULT_API_BASE_URL,
        api_key: str = "",
        model: str = DEFAULT_MODEL,
        temperature: float = 0.4,
        timeout: int = 120,
        max_retries: int = 5,
        use_env_proxy: bool = False,
        enable_thinking: bool = False,
        system_prompt: str = "",
        request_sleep: float = 0.0,
    ) -> None:
        self.api_base_url = api_base_url
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.timeout = timeout
        self.max_retries = max_retries
        self.use_env_proxy = use_env_proxy
        self.enable_thinking = enable_thinking
        self.system_prompt = system_prompt
        self.request_sleep = request_sleep

    def complete(self, prompt: str, **_: Any) -> str:
        messages = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": prompt})
        result = call_chat_completion(
            api_base_url=self.api_base_url,
            api_key=self.api_key,
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            timeout=self.timeout,
            max_retries=self.max_retries,
            use_env_proxy=self.use_env_proxy,
            enable_thinking=self.enable_thinking,
        )
        if not result["ok"]:
            raise RuntimeError(result.get("error") or "model call failed")
        if self.request_sleep > 0:
            time.sleep(self.request_sleep)
        return result["content"]
