"""Gemini chat target for offline SkillOpt experiments."""

import json
import os
from pathlib import Path
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

GEMINI_OPENAI_URL = "https://generativelanguage.googleapis.com/v1beta/openai"


def load_gemini_key() -> str:
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if key:
        return key
    try:
        with Path(".env").open(encoding="utf-8") as config:
            for line in config:
                name, separator, value = line.partition("=")
                if separator and name.strip() == "GEMINI_API_KEY":
                    return value.strip().strip("'\"")
    except FileNotFoundError:
        pass
    return ""


class GeminiChat:
    def __init__(self, model: str, api_key: str):
        if not api_key:
            raise ValueError("Set GEMINI_API_KEY in the environment or the project's .env file.")
        self.model = model
        self.api_key = api_key
        self.calls = 0

    def chat(self, system: str, payload: dict) -> dict:
        request = Request(GEMINI_OPENAI_URL + "/chat/completions",
                          headers={"Authorization": f"Bearer {self.api_key}",
                                   "Content-Type": "application/json"},
                          data=json.dumps({
                              "model": self.model,
                              "temperature": 0,
                              "response_format": {"type": "json_object"},
                              "messages": [
                                  {"role": "system", "content": system},
                                  {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
                              ],
                          }).encode())
        reply = self._send(request)
        try:
            obj = json.loads(reply["choices"][0]["message"]["content"])
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise RuntimeError("Gemini did not return valid structured output.") from exc
        if not isinstance(obj, dict):
            raise RuntimeError("Gemini returned JSON that was not an object.")
        return obj

    def _send(self, request: Request) -> dict:
        for attempt in range(3):
            self.calls += 1
            try:
                with urlopen(request, timeout=60) as response:
                    return json.load(response)
            except HTTPError as exc:
                retry_after = exc.headers.get("Retry-After", "")
                if attempt < 2 and exc.code == 429 and retry_after.isdecimal():
                    delay = int(retry_after)
                    if delay <= 30:
                        sleep(max(delay, 1))
                        continue
                if attempt == 2 or exc.code not in {502, 503, 504}:
                    raise RuntimeError(f"Gemini returned HTTP {exc.code}. Check model access and quota.") from None
            except (URLError, TimeoutError) as exc:
                if attempt == 2:
                    raise RuntimeError("Could not reach the Gemini API.") from exc
            sleep(2 ** attempt)
