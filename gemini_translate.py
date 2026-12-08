"""SiliconFlow Hunyuan-MT translation adapter for the existing Telegram news bot.

The old function name and file name are intentionally preserved, so bot.py
continues to import `translate_news_batch` without any changes.
"""

import os
import time

import requests

MODEL = os.getenv("SILICONFLOW_MODEL", "tencent/Hunyuan-MT-7B").strip()
API_URL = "https://api.siliconflow.cn/v1/chat/completions"
RETRYABLE_STATUS = {429, 500, 502, 503, 504}
MAX_ATTEMPTS = 3
REQUEST_INTERVAL = float(os.getenv("SILICONFLOW_REQUEST_INTERVAL", "1.0"))


def _translate_one_part(session, api_key, original):
    """Translate exactly one title/body part; do not request JSON or split it."""
    prompt = "把下面的文本翻译成简体中文，不要额外解释。\n\n" + original
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "temperature": 0.3,
        "max_tokens": max(512, min(4096, len(original) * 2 + 256)),
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            response = session.post(
                API_URL, headers=headers, json=payload, timeout=(10, 90)
            )
        except (requests.Timeout, requests.ConnectionError) as exc:
            if attempt == MAX_ATTEMPTS:
                raise
            delay = 5 * (2 ** (attempt - 1))
            print(f"SiliconFlow network error ({type(exc).__name__}); retry in {delay}s")
            time.sleep(delay)
            continue

        if response.status_code in RETRYABLE_STATUS and attempt < MAX_ATTEMPTS:
            retry_after = response.headers.get("Retry-After", "")
            delay = min(60, int(retry_after)) if retry_after.isdigit() else 5 * (2 ** (attempt - 1))
            print(f"SiliconFlow HTTP {response.status_code}; retry in {delay}s")
            time.sleep(delay)
            continue

        # Important: raise the original requests.HTTPError, which bot.py already
        # recognizes as a retryable translation failure for 429/5xx.
        response.raise_for_status()

        try:
            result = response.json()["choices"][0]
            if result.get("finish_reason") == "length":
                raise ValueError("SiliconFlow translation truncated by token limit")
            translation = result["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise ValueError("SiliconFlow returned an invalid translation response") from exc

        if not isinstance(translation, str) or not translation.strip():
            raise ValueError("SiliconFlow returned an empty translation")
        return translation.strip()

    raise RuntimeError("SiliconFlow retry loop exhausted")


def translate_news_batch(news_items):
    """Compatible with bot.py: {news_id: [Chinese title, Chinese paragraphs...] }.

    Unlike the old Gemini implementation, each source paragraph is translated
    in its own API call, so the number/order of output paragraphs is preserved.
    """
    if not 1 <= len(news_items) <= 5:
        raise ValueError("Each news group must contain 1-5 posts")

    api_key = os.getenv("SILICONFLOW_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("SILICONFLOW_API_KEY is missing")

    translations = {}
    with requests.Session() as session:
        for item in news_items:
            news_id = item["id"]
            parts = item["parts"]
            if (news_id in translations or not isinstance(parts, list) or not parts
                    or not all(isinstance(p, str) and p.strip() for p in parts)):
                raise ValueError("Duplicate ID or invalid English news paragraph")

            zh_parts = []
            for index, original in enumerate(parts, start=1):
                print(f"SiliconFlow {news_id}: translating part {index}/{len(parts)}")
                zh_parts.append(_translate_one_part(session, api_key, original))
                if REQUEST_INTERVAL > 0:
                    time.sleep(REQUEST_INTERVAL)
            translations[news_id] = zh_parts

    return translations
