from typing import Literal, get_args

from pydantic import BaseModel, Field, field_validator

Category = Literal[
    "Active Directory",
    "Email / Outlook",
    "Network / VPN",
    "Microsoft 365 / Teams",
    "IT Services",
    "Workstation",
    "Other",
]
Priority = Literal["Critical", "High", "Medium", "Low"]
TicketType = Literal["Incident", "Service Request", "Consultation"]

ASSIGNMENT_GROUPS = {
    "Active Directory": "Служба учётных записей",
    "Email / Outlook": "Почтовая поддержка",
    "Network / VPN": "Сетевая поддержка",
    "Microsoft 365 / Teams": "Поддержка Microsoft 365",
    "IT Services": "Поддержка корпоративных систем",
    "Workstation": "Поддержка рабочих мест",
    "Other": "Первая линия (Service Desk)",
}

# Russian words the model may write instead of the exact values
ALIASES = {
    "критический": "Critical",
    "высокий": "High",
    "средний": "Medium",
    "низкий": "Low",
    "инцидент": "Incident",
    "запрос": "Service Request",
    "запрос на обслуживание": "Service Request",
    "консультация": "Consultation",
}


def pick(value, options):
    """Fix small spelling differences, e.g. 'network/vpn' -> 'Network / VPN'."""
    text = str(value).strip().lower()
    if text in ALIASES:
        return ALIASES[text]
    for option in options:
        same = text.replace(" ", "") == option.lower().replace(" ", "")
        if same or text.startswith(option.lower() + " "):
            return option
    return value


class Signals(BaseModel):
    affected: Literal["one", "department", "company", "unknown"] = "unknown"
    workaround: Literal["yes", "no", "unknown"] = "unknown"
    critical_service: Literal["yes", "no", "unknown"] = "unknown"

    @field_validator("affected", "workaround", "critical_service", mode="before")
    @classmethod
    def unknown_if_unexpected(cls, value, info):
        allowed = {
            "affected": ["one", "department", "company"],
            "workaround": ["yes", "no"],
            "critical_service": ["yes", "no"],
        }[info.field_name]
        value = str(value).strip().lower()
        value = {"true": "yes", "false": "no"}.get(value, value)
        return value if value in allowed else "unknown"


class Ticket(BaseModel):
    # filled by code: ticket_id, created_at, assignment_group, status, flags
    ticket_id: str = ""
    created_at: str = ""
    summary: str
    category: Category
    type: TicketType
    priority: Priority
    priority_reason: str
    signals: Signals = Field(default_factory=Signals)
    assignment_group: str = ""
    status: Literal["New", "Pending Information"] = "New"
    recommendations: list[str] = Field(min_length=1)
    reasoning: str
    needs_clarification: bool = False
    clarifying_questions: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0, le=1)
    flags: list[str] = Field(default_factory=list)

    @field_validator("category", mode="before")
    @classmethod
    def fix_category(cls, value):
        return pick(value, get_args(Category))

    @field_validator("priority", mode="before")
    @classmethod
    def fix_priority(cls, value):
        return pick(value, get_args(Priority))

    @field_validator("type", mode="before")
    @classmethod
    def fix_type(cls, value):
        return pick(value, get_args(TicketType))

    @field_validator("recommendations", "clarifying_questions", mode="before")
    @classmethod
    def to_list(cls, value):
        return [value] if isinstance(value, str) else value

    @field_validator("confidence", mode="before")
    @classmethod
    def to_fraction(cls, value):
        value = float(value)
        return value / 100 if value > 1 else value
