"""Gemini helper functions for the Prompt Lab. Never print or log API keys."""
from __future__ import annotations

import os
import time
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
MODEL_ID = os.getenv("MODEL_ID", "").strip()

def validate_config() -> None:
    if not API_KEY or API_KEY == "PASTE_YOUR_GEMINI_API_KEY_HERE":
        raise RuntimeError("GEMINI_API_KEY is missing. Add it to your local .env file.")
    if not MODEL_ID or MODEL_ID == "PASTE_CURRENT_FLASH_MODEL_ID_HERE":
        raise RuntimeError("MODEL_ID is missing. Check Google AI Studio and add the exact current model ID to .env.")

def get_client() -> genai.Client:
    validate_config()
    return genai.Client(api_key=API_KEY)

def generate_text(
    prompt: str,
    *,
    system_instruction: str | None = None,
    temperature: float = 0.2,
    top_p: float | None = 0.95,
    top_k: int | None = None,
    max_output_tokens: int = 512,
    stop_sequences: list[str] | None = None,
) -> dict[str, Any]:
    """Return text, token counts, latency, and model. Raises API errors to caller."""
    client = get_client()
    config_args: dict[str, Any] = {
        "temperature": temperature,
        "max_output_tokens": max_output_tokens,
    }
    if top_p is not None:
        config_args["top_p"] = top_p
    if top_k is not None:
        config_args["top_k"] = top_k
    if stop_sequences:
        config_args["stop_sequences"] = stop_sequences
    if system_instruction:
        config_args["system_instruction"] = system_instruction

    start = time.perf_counter()
    response = client.models.generate_content(
        model=MODEL_ID,
        contents=prompt,
        config=types.GenerateContentConfig(**config_args),
    )
    latency = time.perf_counter() - start
    usage = getattr(response, "usage_metadata", None)
    return {
        "text": (getattr(response, "text", None) or "").strip(),
        "latency_seconds": round(latency, 3),
        "prompt_tokens": getattr(usage, "prompt_token_count", None) if usage else None,
        "output_tokens": getattr(usage, "candidates_token_count", None) if usage else None,
        "total_tokens": getattr(usage, "total_token_count", None) if usage else None,
        "model": MODEL_ID,
    }

def classify_tweet(tweet: str, technique: str = "zero-shot", temperature: float = 0.0) -> dict[str, Any]:
    labels = "positive, neutral, negative"
    base = (
        "Classify the airline tweet sentiment. Return ONLY valid JSON with exactly "
        '{"sentiment":"positive|neutral|negative","reason":"brief reason"}.\n'
        f"Tweet: {tweet}"
    )
    if technique == "one-shot":
        base = (
            'Example: Tweet: "The crew was kind and helpful." '
            'Output: {"sentiment":"positive","reason":"kind and helpful crew"}\n' + base
        )
    elif technique == "few-shot":
        examples = [
            ('"The flight was delayed for hours and nobody helped."', "negative"),
            ('"Boarding started on time and the staff were friendly."', "positive"),
            ('"My flight is scheduled for 8 pm."', "neutral"),
            ('"Lost my bag. Very disappointed."', "negative"),
            ('"Thanks for the quick and polite assistance."', "positive"),
            ('"Can you confirm my booking reference?"', "neutral"),
        ]
        examples_text = "\n".join(
            f'Tweet: {t}\nOutput: {{"sentiment":"{lab}","reason":"example"}}'
            for t, lab in examples
        )
        base = "Use these examples as guidance:\n" + examples_text + "\n\n" + base
    elif technique == "role-json":
        base = "You are a careful airline customer-experience analyst. " + base
    elif technique == "cot":
        base = (
            "Think through the sentiment carefully internally. Do not reveal private "
            "chain-of-thought. Return only the requested JSON with a short evidence summary.\n" + base
        )
    return generate_text(
        base,
        temperature=temperature,
        max_output_tokens=160,
        system_instruction=f"Allowed labels: {labels}. Do not invent details.",
    )

def parse_sentiment(text: str) -> str | None:
    """Extract a valid sentiment from model JSON; return None for invalid output."""
    import json, re
    try:
        obj = json.loads(text)
        value = str(obj.get("sentiment", "")).strip().lower()
        return value if value in {"positive", "neutral", "negative"} else None
    except Exception:
        match = re.search(r'"sentiment"\s*:\s*"(positive|neutral|negative)"', text, re.I)
        return match.group(1).lower() if match else None
