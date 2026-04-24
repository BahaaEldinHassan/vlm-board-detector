from __future__ import annotations

import base64
import json
import mimetypes
import platform
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests


@dataclass(frozen=True, slots=True)
class LlamaServerConfig:
    server_binary: Path
    model_path: Path
    mmproj_path: Path
    host: str = "127.0.0.1"
    port: int = 8080
    ctx_size: int = 8192
    n_gpu_layers: int = 99

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"


def build_llama_server_command(config: LlamaServerConfig) -> list[str]:
    command = [
        str(config.server_binary),
        "-m",
        str(config.model_path),
        "--mmproj",
        str(config.mmproj_path),
        "--host",
        config.host,
        "--port",
        str(config.port),
        "-c",
        str(config.ctx_size),
        "-ngl",
        str(config.n_gpu_layers),
    ]
    if platform.system().lower() == "windows":
        return command
    return command


class LlamaCppClient:
    def __init__(self, base_url: str = "http://127.0.0.1:8080", timeout_seconds: int = 180):
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    def is_ready(self) -> bool:
        for path in ("/health", "/v1/models"):
            try:
                response = requests.get(f"{self.base_url}{path}", timeout=5)
                if response.status_code < 500:
                    return True
            except requests.RequestException:
                continue
        return False

    def wait_until_ready(self, timeout_seconds: int = 120) -> bool:
        deadline = time.time() + timeout_seconds
        while time.time() < deadline:
            if self.is_ready():
                return True
            time.sleep(1)
        return False

    def infer_image(
        self,
        image_path: str | Path,
        prompt: str,
        model: str = "qwen3vl-8b-gguf",
        max_tokens: int = 2048,
        temperature: float = 0.1,
        top_p: float = 0.8,
    ) -> str:
        payload = {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": image_to_data_url(image_path)},
                        },
                    ],
                }
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
        }
        response = requests.post(
            f"{self.base_url}/v1/chat/completions",
            json=payload,
            timeout=self.timeout_seconds,
        )
        response.raise_for_status()
        data = response.json()
        return _extract_message_content(data)


def image_to_data_url(image_path: str | Path) -> str:
    path = Path(image_path)
    mime_type = mimetypes.guess_type(path.name)[0] or "image/jpeg"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def start_server(config: LlamaServerConfig) -> subprocess.Popen[str]:
    command = build_llama_server_command(config)
    return subprocess.Popen(command, text=True)


def _extract_message_content(data: dict[str, Any]) -> str:
    choices = data.get("choices") or []
    if not choices:
        raise ValueError("llama.cpp response did not contain choices")
    message = choices[0].get("message") or {}
    content = message.get("content")
    if isinstance(content, str):
        return content
    return json.dumps(content)
