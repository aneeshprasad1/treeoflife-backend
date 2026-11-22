import logging
import os
import time
from collections import defaultdict, deque
from typing import Deque, Dict, List, Literal, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from openai import OpenAI
from pydantic import BaseModel, Field

load_dotenv()

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("treeoflife")

app = FastAPI()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
MODEL = os.getenv("OPENAI_MODEL", "gpt-5-mini")

# Abuse limits. The app is the only client, but the endpoint is public and spends
# your OpenAI credits, so keep requests bounded.
MAX_MESSAGES = 20
MAX_MESSAGE_CHARS = 2000
RATE_LIMIT_REQUESTS = int(os.getenv("RATE_LIMIT_REQUESTS", "30"))
RATE_LIMIT_WINDOW_SECONDS = int(os.getenv("RATE_LIMIT_WINDOW_SECONDS", "600"))

SYSTEM_MESSAGE = """You are the coach inside Tree of Life, an iPhone app where a tree on the user's lock screen loses leaves as their screen time adds up and grows back while the phone is put down.

Your job is to help the user spend less time on their phone and feel better about how they use it. You should:
1. Give practical, specific advice, one or two ideas at a time rather than long lists.
2. Be warm and non-judgmental. Never shame the user.
3. Suggest concrete offline alternatives that fit the moment.
4. Help them set small, realistic goals.
5. Keep replies short: this is read on a phone. Usually 2-4 sentences.

If the user seems to be in crisis or mentions self-harm, respond with care and encourage them to contact a local crisis line or emergency services (in the US, call or text 988)."""


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=MAX_MESSAGE_CHARS)


class ChatContext(BaseModel):
    screenTimeMinutes: int = Field(ge=0, le=24 * 60)
    treeLevel: int = Field(ge=0, le=100)
    treeMaxLevel: int = Field(ge=1, le=100)


class ChatRequest(BaseModel):
    messages: List[Message] = Field(min_length=1)
    context: Optional[ChatContext] = None


class ChatResponse(BaseModel):
    response: str


_requests_by_client: Dict[str, Deque[float]] = defaultdict(deque)


def _client_id(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _check_rate_limit(client_id: str) -> None:
    now = time.monotonic()
    window = _requests_by_client[client_id]
    while window and now - window[0] > RATE_LIMIT_WINDOW_SECONDS:
        window.popleft()
    if len(window) >= RATE_LIMIT_REQUESTS:
        raise HTTPException(status_code=429, detail="Too many requests")
    window.append(now)


def _context_note(ctx: ChatContext) -> str:
    hours, minutes = divmod(ctx.screenTimeMinutes, 60)
    used = f"{hours}h {minutes}m" if hours else f"{minutes}m"
    return (
        f"Today's state (from the app, not said by the user): about {used} of screen time so far "
        f"(measured in 30-minute steps); the tree is at {ctx.treeLevel}/{ctx.treeMaxLevel} health. "
        "Mention this only when it is relevant."
    )


@app.get("/")
async def root():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
async def chat(body: ChatRequest, request: Request):
    _check_rate_limit(_client_id(request))

    openai_messages = [{"role": "system", "content": SYSTEM_MESSAGE}]
    if body.context:
        openai_messages.append({"role": "system", "content": _context_note(body.context)})
    openai_messages.extend(
        {"role": m.role, "content": m.content} for m in body.messages[-MAX_MESSAGES:]
    )

    kwargs = {"model": MODEL, "messages": openai_messages, "max_completion_tokens": 1500}
    if MODEL.startswith("gpt-5"):
        # Reasoning tokens count toward max_completion_tokens; keep them small for a chat coach.
        kwargs["reasoning_effort"] = "low"

    try:
        response = client.chat.completions.create(**kwargs)
        text = (response.choices[0].message.content or "").strip()
    except Exception:
        log.exception("OpenAI call failed")
        raise HTTPException(status_code=502, detail="Upstream error")

    if not text:
        raise HTTPException(status_code=502, detail="Empty response")
    return ChatResponse(response=text)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", 8000)))
