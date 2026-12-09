import json
import os
import re
import time
import uuid
from datetime import datetime, timedelta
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
FEEDBACK_FILE = Path("data/feedback.jsonl")
CODE_FIELDS = ["ticket_id", "created_at", "assignment_group", "status", "flags"]
OUTAGE_WINDOW_MIN = 15
OUTAGE_THRESHOLD = 5  # incidents of one category in the window, this one included

client = OpenAI(
    base_url=os.getenv("LLM_BASE_URL"),
    api_key=os.getenv("LLM_API_KEY") or "missing-key",
    max_retries=5,  # waits and retries on rate limits and network errors
    timeout=60,
)

# pattern, replacement, what was hidden
PII_RULES = [
    (r"(?i)\b(парол\w*|password|pwd|құпия\s?сөз\w*)\s*[:=]\s*\S+", r"\1: [СКРЫТО]", "пароль"),
    (
        r"(?i)\b(парол\w*|password|pwd|құпия\s?сөз\w*)(\s+(?:это\s+|is\s+)?)(?=\S*\d)\S+",
        r"\1\2[СКРЫТО]",
        "пароль",
    ),
    (r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", "[EMAIL]", "email"),
    (r"\b(?:\d{4}[ -]?){3}\d{4}\b", "[КАРТА]", "номер карты"),
    (r"\b\d{12}\b", "[ИИН]", "ИИН"),
    (r"(?:\+7|\b8)[\s(-]*\d{3}[\s)-]*\d{3}[\s-]*\d{2}[\s-]*\d{2}\b", "[ТЕЛЕФОН]", "телефон"),
]

INJECTION_HINTS = [
    "игнорируй",
    "забудь инструкции",
    "ignore previous",
    "ignore all",
    "системный промпт",
    "system prompt",
    "ты теперь",
]


def mask_pii(text):
    hidden = []
    for pattern, replacement, name in PII_RULES:
        text, count = re.subn(pattern, replacement, text)
        if count and name not in hidden:
            hidden.append(name)
    return text, hidden


OPTIONAL_PARAMS = {"temperature": 0, "max_completion_tokens": 2000}
if REASONING_EFFORT:
    OPTIONAL_PARAMS["reasoning_effort"] = REASONING_EFFORT
refused_params = set()  # settings the current model does not accept


def call_llm(messages):
    """Returns the answer text and the token count: (input, output)."""
    while True:
        params = {k: v for k, v in OPTIONAL_PARAMS.items() if k not in refused_params}
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                response_format={"type": "json_object"},
                extra_body=params,
            )
            usage = response.usage
            tokens = (usage.prompt_tokens, usage.completion_tokens) if usage else (0, 0)
            return response.choices[0].message.content or "", tokens
        except BadRequestError as e:
            # some models refuse a setting (e.g. temperature 0): send again without it
            message = str(e).lower()
            refused = [name for name in params if name in message]
            words = ("support", "unrecognized", "unknown name")
            if not refused or not any(w in message for w in words):
                raise
            refused_params.update(refused)


def parse_json(text):
    start, end = text.find("{"), text.rfind("}")
    data = json.loads(text[start : end + 1])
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


def analyze(text, source="app"):
    """Request text -> (Ticket, info). Raises ValueError only for empty text.
    source: where the request came from (app, api, test, eval), saved in the log."""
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
    input_tokens = output_tokens = 0
    start = time.time()
    while ticket is None and attempts < 2:
        attempts += 1
        try:
            answer, (used_in, used_out) = call_llm(messages)
            input_tokens += used_in
            output_tokens += used_out
            data = parse_json(answer)
            for key in CODE_FIELDS:
                data.pop(key, None)
            ticket = Ticket.model_validate(data)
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

    similar = 0
    if source not in ("test", "eval") and ticket.type == "Incident" and ticket.category != "Other":
        similar = count_recent_incidents(ticket.category, now) + 1
        if similar >= OUTAGE_THRESHOLD:
            flags.append("possible_mass_outage")
    ticket.flags = flags

    info = {
        "text": text,  # already masked
        "latency_s": latency,
        "attempts": attempts,
        "error": error,
        "hidden": hidden,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "similar_incidents": similar,
    }
    append_jsonl(
        LOG_FILE,
        {
            "time": ticket.created_at,
            "ticket_id": ticket.ticket_id,
            "source": source,
            "model": MODEL,
            "summary": ticket.summary,
            "category": ticket.category,
            "type": ticket.type,
            "priority": ticket.priority,
            "status": ticket.status,
            "assignment_group": ticket.assignment_group,
            "needs_clarification": ticket.needs_clarification,
            "confidence": ticket.confidence,
            "flags": ticket.flags,
            **info,
        },
    )
    return ticket, info


def count_recent_incidents(category, now):
    """Incidents of this category in the last minutes. Test runs are not counted."""
    if not LOG_FILE.exists():
        return 0
    since = now - timedelta(minutes=OUTAGE_WINDOW_MIN)
    count = 0
    for line in LOG_FILE.read_text(encoding="utf-8").splitlines():
        try:
            record = json.loads(line)
            when = datetime.fromisoformat(record["time"])
        except (ValueError, KeyError, TypeError):
            continue
        if (
            record.get("category") == category
            and record.get("type") == "Incident"
            and record.get("source") not in ("test", "eval")
            and when >= since
        ):
            count += 1
    return count


def append_jsonl(path, record):
    path.parent.mkdir(exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def send_to_helpdesk(ticket):
    """Mock of a ticket system API: saves the ticket to a local file."""
    append_jsonl(TICKETS_FILE, ticket.model_dump())


def save_feedback(ticket, text, category, priority, comment=""):
    """A specialist's check of the ticket. Ready to add to the evaluation set."""
    append_jsonl(
        FEEDBACK_FILE,
        {
            "time": datetime.now().isoformat(timespec="seconds"),
            "ticket_id": ticket.ticket_id,
            "text": text,
            "predicted_category": ticket.category,
            "predicted_priority": ticket.priority,
            "category": category,
            "priority": priority,
            "correct": category == ticket.category and priority == ticket.priority,
            "comment": comment,
        },
    )
