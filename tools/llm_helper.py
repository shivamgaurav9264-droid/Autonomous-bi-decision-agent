import json
import re
from typing import Type, TypeVar
from groq import Groq
from pydantic import BaseModel
from config import GROQ_API_KEY, GROQ_MODEL

client = Groq(api_key=GROQ_API_KEY)
T = TypeVar("T", bound=BaseModel)

def _extract_json_block(raw_text: str) -> str:
    # Strip <think>...</think> blocks if present
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", raw_text, flags=re.IGNORECASE).strip()
    # Extract fenced ```json ... ``` if present
    fence_match = re.search(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", cleaned, re.IGNORECASE)
    if fence_match:
        return fence_match.group(1).strip()
    # Fallback: slice from first '{' to last '}'
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return cleaned[start : end + 1]
    return cleaned

def call_structured_llm(prompt: str, schema_cls: Type[T], temperature: float = 0.0) -> T:
    messages = [{"role": "user", "content": prompt}]
    last_error = None

    for attempt in range(2):
        resp = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=messages,
            temperature=temperature,
            max_completion_tokens=4096,
        )
        raw_content = resp.choices[0].message.content or ""
        json_str = _extract_json_block(raw_content)

        try:
            data = json.loads(json_str)
            return schema_cls.model_validate(data)
        except Exception as exc:
            last_error = exc
            messages.append({"role": "assistant", "content": raw_content})
            messages.append({
                "role": "user",
                "content": (
                    f"Your previous output failed JSON/schema validation with error: {exc}.\n"
                    f"Return ONLY a valid JSON object matching the required schema, with no extra prose."
                ),
            })

    raise ValueError(f"LLM failed structured validation after retry: {last_error}")
