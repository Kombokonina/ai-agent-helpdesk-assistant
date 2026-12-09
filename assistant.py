import json
import os
import re
import time
import uuid
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from openai import APIError, BadRequestError, OpenAI

from prompts import RETRY_TEXT, build_messages
from schemas import ASSIGNMENT_GROUPS, Ticket

load_dotenv()

MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
REASONING_EFFORT = os.getenv("LLM_REASONING_EFFORT")
MAX_CHARS = 2000
LOG_FILE = Path("logs/requests.jsonl")
TICKETS_FILE = Path("data/tickets.jsonl")
CODE_FIELDS = ["ticket_id", "created_at", "assignment_group", "status", "flags"]

client = OpenAI(
    base_url=os.getenv("LLM_BASE_URL"),
    api_key=os.getenv("LLM_API_KEY") or "missing-key",
    max_retries=5,  # waits and retries on rate limits and network errors
    timeout=60,
)

# pattern, replacement, what was hidden
PII_RULES = [
    (r"(?i)\b(парол\w*|password|pwd|құпия\s?сөз\w*)\s*[:=]\s*\S+", r"\1: [СКРЫТО]", "пароль"),
    (r"(?i)\b(парол\w*|password|pwd|құпия\s?сөз\w*)(\s+(?:это\s+|is\s+)?)(?=\S*\d)\S+", r"\1\2[СКРЫТО]", "пароль"),
    (r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", "[EMAIL]", "email"),
    (r"\b(?:\d{4}[ -]?){3}\d{4}\b", "[КАРТА]", "номер карты"),
    (r"\b\d{12}\b", "[ИИН]", "ИИН"),
    (r"(?:\+7|\b8)[\s(-]*\d{3}[\s)-]*\d{3}[\s-]*\d{2}[\s-]*\d{2}\b", "[ТЕЛЕФОН]", "телефон"),
]

INJECTION_HINTS = [
    "игнорируй", "забудь инструкции", "ignore previous", "ignore all",
    "системный промпт", "system prompt", "ты теперь",
]


def mask_pii(text):
    hidden = []
    for pattern, replacement, name in PII_RULES:
        text, count = re.subn(pattern, replacement, text)
        if count and name not in hidden:
            hidden.append(name)
    return text, hidden


def call_llm(messages):
    extra = {"reasoning_effort": REASONING_EFFORT} if REASONING_EFFORT else {}
    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=0,
        max_tokens=2000,
        response_format={"type": "json_object"},
        extra_body=extra,
    )
    return response.choices[0].message.content or ""


def parse_json(text):
    start, end = text.find("{"), text.rfind("}")
    data = json.loads(text[start:end + 1])
    if not isinstance(data, dict):
        raise ValueError("ответ не является JSON-объектом")
    return data


def fallback_ticket(text):
    return Ticket(
        summary=text[:80],
        category="Other",
        type="Incident",
        priority="Medium",
        priority_reason="Автоматический анализ недоступен, приоритет предварительный.",
        recommendations=["Передать обращение специалисту первой линии для ручной обработки"],
        reasoning="LLM не ответила или дважды вернула некорректный ответ.",
        confidence=0.0,
    )


def analyze(text):
    """Request text -> (Ticket, info). Raises ValueError only for empty text."""
    text = (text or "").strip()
    if not text:
        raise ValueError("Пустое обращение")

    flags = []
    if len(text) > MAX_CHARS:
        text = text[:MAX_CHARS]
        flags.append("text_truncated")
    text, hidden = mask_pii(text)
    if hidden:
        flags.append("pii_masked")
    if any(hint in text.lower() for hint in INJECTION_HINTS):
        flags.append("possible_prompt_injection")

    messages = build_messages(text)
    ticket, error, attempts = None, "", 0
    start = time.time()
    for attempts in (1, 2):
        try:
            data = parse_json(call_llm(messages))
            for key in CODE_FIELDS:
                data.pop(key, None)
            ticket = Ticket.model_validate(data)
            break
        except (ValueError, BadRequestError) as e:
            # bad JSON, wrong fields or JSON rejected by the API: try once more
            error = f"{type(e).__name__}: {str(e)[:300]}"
            messages = messages + [{"role": "user", "content": RETRY_TEXT.format(error=error)}]
        except APIError as e:
            # wrong key, no access, API down: no point in asking again
            error = f"{type(e).__name__}: {str(e)[:300]}"
            break
    latency = round(time.time() - start, 2)

    if ticket is None:
        ticket = fallback_ticket(text)
        flags.append("fallback")
    else:
        error = ""

    now = datetime.now()
    ticket.ticket_id = f"HD-{now:%Y%m%d}-{uuid.uuid4().hex[:4].upper()}"
    ticket.created_at = now.isoformat(timespec="seconds")
    ticket.assignment_group = ASSIGNMENT_GROUPS[ticket.category]
    ticket.status = "Pending Information" if ticket.needs_clarification else "New"
    ticket.flags = flags

    info = {"latency_s": latency, "attempts": attempts, "error": error, "hidden": hidden}
    write_log(ticket, info, text)
    return ticket, info


def write_log(ticket, info, text):
    record = {
        "time": ticket.created_at,
        "ticket_id": ticket.ticket_id,
        "model": MODEL,
        "text": text,  # already masked
        "category": ticket.category,
        "priority": ticket.priority,
        "confidence": ticket.confidence,
        "flags": ticket.flags,
        **info,
    }
    LOG_FILE.parent.mkdir(exist_ok=True)
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def send_to_helpdesk(ticket):
    """Mock of a ticket system API: saves the ticket to a local file."""
    TICKETS_FILE.parent.mkdir(exist_ok=True)
    with TICKETS_FILE.open("a", encoding="utf-8") as f:
        f.write(ticket.model_dump_json() + "\n")
