"""SiliconFlow Hunyuan-MT translator for the Telegram news bot.

The filename and public function name are intentionally retained so bot.py
can keep importing translate_news_batch without a structural rewrite.
"""

import os
import re
import time
from decimal import Decimal, InvalidOperation

import requests

MODEL = os.getenv("SILICONFLOW_MODEL", "tencent/Hunyuan-MT-7B").strip()
API_URL = "https://api.siliconflow.cn/v1/chat/completions"
RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}
MAX_ATTEMPTS = 3
MAX_OUTPUT_TOKENS = 4096
REQUEST_INTERVAL = float(os.getenv("SILICONFLOW_REQUEST_INTERVAL", "1.0"))


class TranslationTruncated(ValueError):
    """SiliconFlow stopped before completing the translation."""


# Protect monetary values from being scaled, rounded, or invented by the model.
MONEY_RE = re.compile(
    r"(?P<currency>US\$|CA\$|AU\$|NZ\$|HK\$|S\$|USD|CAD|AUD|NZD|HKD|SGD|\$)\s*"
    r"(?P<number>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"\s*(?P<scale>trillion|billion|million|thousand|tn|bn|mn|m|k)?\b",
    re.IGNORECASE,
)

USERNAME_LINE_PATTERNS = [
    re.compile(r"^(?:to|from|via)\s+[A-Za-z0-9_.-]+\s*\(@[A-Za-z0-9_]{3,32}\)$", re.I),
    re.compile(r"^(?:to|from|via)\s+@[A-Za-z0-9_]{3,32}$", re.I),
    re.compile(r"^@[A-Za-z0-9_]{3,32}$"),
    re.compile(r"^[A-Za-z0-9_.-]+\s*\(@[A-Za-z0-9_]{3,32}\)$"),
]

CURRENCY_NAMES = {
    "USD": "美元", "$": "美元", "US$": "美元",
    "CAD": "加元", "CA$": "加元",
    "AUD": "澳元", "AU$": "澳元",
    "NZD": "新西兰元", "NZ$": "新西兰元",
    "HKD": "港元", "HK$": "港元",
    "SGD": "新加坡元", "S$": "新加坡元",
}
SCALE_FACTORS = {
    "": Decimal("1"), "k": Decimal("1000"), "thousand": Decimal("1000"),
    "m": Decimal("1000000"), "mn": Decimal("1000000"),
    "million": Decimal("1000000"), "bn": Decimal("1000000000"),
    "billion": Decimal("1000000000"), "tn": Decimal("1000000000000"),
    "trillion": Decimal("1000000000000"),
}


def _is_username_metadata(text):
    value = text.strip()
    return any(pattern.fullmatch(value) for pattern in USERNAME_LINE_PATTERNS)


def _format_decimal(value):
    text = format(value.normalize(), "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def _format_money(match):
    symbol = match.group("currency").upper()
    currency = CURRENCY_NAMES.get(symbol, "美元")
    number = Decimal(match.group("number").replace(",", ""))
    scale = (match.group("scale") or "").lower()
    total = number * SCALE_FACTORS[scale]

    if total >= Decimal("1000000000000"):
        amount = total / Decimal("1000000000000")
        unit = "万亿" + currency
    elif total >= Decimal("100000000"):
        amount = total / Decimal("100000000")
        unit = "亿" + currency
    elif total >= Decimal("10000"):
        amount = total / Decimal("10000")
        unit = "万" + currency
    else:
        amount = total
        unit = currency

    return _format_decimal(amount) + unit


def _protect_money(text):
    replacements = {}

    def replace(match):
        token = f"ZXQAMOUNT{len(replacements)}QXZ"
        replacements[token] = _format_money(match)
        return token

    return MONEY_RE.sub(replace, text), replacements


def _restore_money(translation, replacements):
    for token, value in replacements.items():
        if translation.count(token) != 1:
            raise ValueError(f"Translation changed or omitted protected amount: {token}")
        translation = translation.replace(token, value)
    return translation


def _mask_money_for_context(text):
    return MONEY_RE.sub("[金额数值已隐藏]", text)


def _build_glossary(article_context):
    # Specific names first. These mappings are used only as translation guidance.
    terms = [
        ("Yangtze Memory Technologies Co., Ltd.", "长江存储科技有限责任公司"),
        ("Yangtze Memory Technologies", "长江存储科技"),
        ("Yangtze Memory", "长江存储"),
        ("The Paper", "澎湃新闻"),
        ("Jensen Huang", "黄仁勋"),
        ("OpenAI", "OpenAI"),
        ("Xiaoxiaobai Pro", "Xiaoxiaobai Pro"),
    ]

    # This is the person identified in the user's example, not a global mapping
    # for every person named Liu He in unrelated articles.
    if re.search(r"\bbrand\s+general\s+manager\s+Liu\s+He\b", article_context, re.I):
        terms.append(("Liu He", "刘赫"))

    return terms


def _build_prompt(original, context, glossary, previous_pairs, money_tokens):
    lines = [
        "把下面的英文新闻片段翻译成简体中文，只输出译文，不要额外解释。",
        "【必须遵守】",
        "1. 忠实翻译原文，不得增加原文没有的信息、背景介绍、来源介绍、编辑按、译者注、总结或评价。",
        "2. 不要添加括号解释。例如媒体、品牌或机构名称后面，不要擅自补充‘这是一份报纸或杂志的名称’之类说明。",
        "3. 人名、公司、品牌、媒体和产品名：有明确、通行的官方中文名称时使用官方名称；没有把握时保留原文，不要猜测或随意音译。",
        "4. 同一篇新闻中的同一个人名、机构名和产品名必须始终使用同一种译法；参考下方术语表和前文译法。",
        "5. 数字、金额、币种、数量级、百分比、日期和单位必须准确。严禁补零、扩大或缩小数量级、四舍五入、推测或改写数值。",
        "6. 特别注意：$1 是 1美元，不是100万美元；$1.5 million 是150万美元；不得把 to $1 翻译成100万美元。",
        "7. ZXQAMOUNT...QXZ 是受保护的金额占位符，必须逐字原样保留，不得翻译、改写、删除或重复。",
        "8. 不要把普通用户名、@账号、转发来源或署名当作新闻内容翻译。若待翻译文本本身只是用户名/来源标记，原样输出。",
        "9. 保留原文的事实关系、否定、比较、时间范围和因果关系，不得自行补全缺失信息。",
        "【本篇新闻上下文：仅用于判断实体、人名和术语，不要翻译或复述】",
        context[:8000],
    ]

    if glossary:
        lines.append("【本篇术语表：优先采用以下译法】")
        lines.extend(f"{source} → {target}" for source, target in glossary)

    if previous_pairs:
        lines.append("【本篇前文已确认译法：仅用于保持专名一致，不要复述】")
        for source, target in previous_pairs[-5:]:
            lines.append(f"原文片段：{source[:500]}\n已采用译法：{target[:500]}")

    if money_tokens:
        lines.append("【金额保护】以下金额已用占位符替代，必须原样保留：")
        lines.extend(money_tokens)

    lines.append("【本次唯一需要翻译的文本】")
    lines.append(original)
    lines.append("只输出对应的简体中文译文。")
    return "\n\n".join(lines)


def _request_translation(session, api_key, prompt, max_tokens):
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "temperature": 0.2,
        "max_tokens": max_tokens,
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
            print(f"SiliconFlow network error ({type(exc).__name__}); retry in {delay}s", flush=True)
            time.sleep(delay)
            continue

        if response.status_code in RETRYABLE_STATUS and attempt < MAX_ATTEMPTS:
            retry_after = response.headers.get("Retry-After", "")
            delay = min(60, int(retry_after)) if retry_after.isdigit() else 5 * (2 ** (attempt - 1))
            print(f"SiliconFlow HTTP {response.status_code}; retry in {delay}s", flush=True)
            time.sleep(delay)
            continue

        response.raise_for_status()

        try:
            choice = response.json()["choices"][0]
            if choice.get("finish_reason") == "length":
                raise TranslationTruncated(
                    f"SiliconFlow translation was truncated (max_tokens={max_tokens})"
                )
            content = choice["message"]["content"]
        except TranslationTruncated:
            raise
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            raise ValueError("SiliconFlow returned an invalid translation response") from exc

        if isinstance(content, list):
            content = "".join(
                part.get("text", "") for part in content if isinstance(part, dict)
            )
        if not isinstance(content, str) or not content.strip():
            raise ValueError("SiliconFlow returned an empty translation")
        return content.strip()

    raise RuntimeError("SiliconFlow retry loop exhausted")


def _translate_with_short_prompt(session, api_key, text, glossary, money_tokens):
    instructions = [
        "把下面的文本翻译成简体中文，只输出译文，不要额外解释。",
        "保留准确的数字、单位和版本号。没有通行中文名的品牌和产品名保留原文。",
    ]
    folded_text = text.casefold()
    matching_terms = [
        f"{source} → {target}"
        for source, target in glossary
        if source.casefold() in folded_text
    ]
    if matching_terms:
        instructions.append("术语：" + "；".join(matching_terms))
    if any(token in text for token in money_tokens):
        instructions.append("保留原文中的金额占位符 ZXQAMOUNT…QXZ，逐字照抄。")
    prompt = "\n".join(instructions) + "\n\n" + text
    max_tokens = min(MAX_OUTPUT_TOKENS, max(1536, len(text) * 3 + 256))
    try:
        return _request_translation(session, api_key, prompt, max_tokens)
    except TranslationTruncated:
        # Split only at whitespace so a word or protected amount stays intact.
        minimum_side = max(24, len(text) // 4)
        split = min(
            (
                match for match in re.finditer(r"\s+", text)
                if match.start() >= minimum_side
                and match.end() <= len(text) - minimum_side
            ),
            key=lambda match: (
                text[match.start() - 1] not in ".!?;",
                abs(match.start() - len(text) // 2),
            ),
            default=None,
        )
        if split is None:
            raise

    print("SiliconFlow still truncated the translation; splitting the source fragment.", flush=True)
    fragments = (text[:split.start()], text[split.end():])
    translations = []
    for fragment in fragments:
        if REQUEST_INTERVAL > 0:
            time.sleep(REQUEST_INTERVAL)
        translations.append(
            _translate_with_short_prompt(session, api_key, fragment, glossary, money_tokens)
        )
    return " ".join(translations)


def _translate_one_part(session, api_key, original, context, glossary, previous_pairs):
    if _is_username_metadata(original):
        print("Skip translation for username/source metadata:", original, flush=True)
        return original

    protected, replacements = _protect_money(original)
    masked_context = _mask_money_for_context(context)
    tokens = list(replacements.keys())
    prompt = _build_prompt(
        protected, masked_context, glossary, previous_pairs, tokens
    )

    max_tokens = min(MAX_OUTPUT_TOKENS, max(1024, len(protected) * 3 + 256))
    use_short_prompt = False
    # Retry once if the model alters a protected money token.
    for content_attempt in range(1, 3):
        if not use_short_prompt:
            try:
                translation = _request_translation(session, api_key, prompt, max_tokens)
            except TranslationTruncated as exc:
                print(f"{exc}; retrying with a shorter prompt.", flush=True)
                use_short_prompt = True
        if use_short_prompt:
            if REQUEST_INTERVAL > 0:
                time.sleep(REQUEST_INTERVAL)
            translation = _translate_with_short_prompt(
                session, api_key, protected, glossary, tokens
            )
        try:
            translation = _restore_money(translation, replacements)
            return translation.strip()
        except ValueError:
            if content_attempt == 2:
                raise
            print("SiliconFlow changed a protected amount; retrying this paragraph.", flush=True)
            time.sleep(2)

    raise ValueError("Unable to preserve monetary values")


def translate_news_batch(news_items):
    """Translate up to five news posts; preserve article context and paragraph order.

    Return shape remains compatible with bot.py:
    {news_id: [Chinese title, Chinese paragraph, ...]}.
    """
    if not 1 <= len(news_items) <= 5:
        raise ValueError("Each news group must contain 1-5 posts")

    api_key = os.getenv("SILICONFLOW_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("SILICONFLOW_API_KEY is missing")

    translated = {}
    with requests.Session() as session:
        for item in news_items:
            news_id = item["id"]
            parts = item["parts"]
            if (
                news_id in translated
                or not isinstance(parts, list)
                or not parts
                or not all(isinstance(part, str) and part.strip() for part in parts)
            ):
                raise ValueError(f"Duplicate ID or invalid English paragraphs: {news_id}")

            context = "\n\n".join(parts)
            glossary = _build_glossary(context)
            previous_pairs = []
            zh_parts = []

            for index, original in enumerate(parts, start=1):
                print(
                    f"SiliconFlow {news_id}: translating part {index}/{len(parts)}",
                    flush=True,
                )
                chinese = _translate_one_part(
                    session, api_key, original, context, glossary, previous_pairs
                )
                zh_parts.append(chinese)
                previous_pairs.append((original, chinese))

                if REQUEST_INTERVAL > 0:
                    time.sleep(REQUEST_INTERVAL)

            if len(zh_parts) != len(parts):
                raise ValueError(f"Translation paragraph count mismatch: {news_id}")
            translated[news_id] = zh_parts

    return translated
