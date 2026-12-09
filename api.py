from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from assistant import MODEL, analyze
from schemas import Ticket

app = FastAPI(
    title="AI HelpDesk Assistant API",
    description="Анализ обращения в IT-поддержку: категория, приоритет, рекомендации и JSON-карточка заявки.",
)


class AnalyzeRequest(BaseModel):
    text: str = Field(examples=["Не работает подключение к VPN."])


@app.post("/analyze", response_model=Ticket)
def analyze_request(request: AnalyzeRequest):
    try:
        ticket, _ = analyze(request.text, source="api")
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    return ticket


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL}
