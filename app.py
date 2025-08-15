import os, json, time, base64, sqlite3, hmac, hashlib, secrets
from typing import List, Dict, Any, Optional
from urllib.parse import urlencode

from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import RedirectResponse, JSONResponse
from pydantic import BaseModel
from dotenv import load_dotenv

# === Load env ===
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL   = os.getenv("OPENAI_MODEL", "gpt-4o")  # or gpt-5 if you have it
AUTO_SEND      = os.getenv("AUTO_SEND", "false").lower() == "true"

GOOGLE_CLIENT_ID     = os.getenv("GOOGLE_CLIENT_ID")
GOOGLE_CLIENT_SECRET = os.getenv("GOOGLE_CLIENT_SECRET")
GOOGLE_REDIRECT_URI  = os.getenv("GOOGLE_REDIRECT_URI")
ALLOWED_EMAIL        = os.getenv("ALLOWED_EMAIL")  # keep single-user first
SECRET_KEY           = os.getenv("SECRET_KEY", secrets.token_hex(32))

BASE_URL             = os.getenv("BASE_URL", "http://localhost:8000")

# === HTTP + OpenAI ===
import httpx
OPENAI_URL = "https://api.openai.com/v1/chat/completions"
OPENAI_HEADERS = {"Authorization": f"Bearer {OPENAI_API_KEY}"}

# === Google libraries ===
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from google.auth.transport.requests import Request as GRequest

# === FastAPI ===
app = FastAPI(title="Autonomous Gmail Triage Agent")

DB_PATH = "gmail_agent.db"
SCOPES = [
    "https://www.googleapis.com/auth/gmail.modify",
    "https://www.googleapis.com/auth/gmail.send",
    "https://www.googleapis.com/auth/gmail.readonly",
    "openid", "email", "profile"
]
AUTH_URI = "https://accounts.google.com/o/oauth2/v2/auth"
TOKEN_URI = "https://oauth2.googleapis.com/token"

# ---------- DB ----------
def db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = db()
    conn.execute("""
      CREATE TABLE IF NOT EXISTS oauth_tokens(
        email TEXT PRIMARY KEY,
        token_json TEXT NOT NULL,
        created_at INTEGER NOT NULL
      )
    """)
    conn.commit()
    conn.close()

init_db()

# ---------- Helpers ----------
def sign_state(payload: dict) -> str:
    body = json.dumps(payload, separators=(",", ":")).encode()
    sig = hmac.new(SECRET_KEY.encode(), body, hashlib.sha256).digest()
    return base64.urlsafe_b64encode(body + b"." + sig).decode()

def verify_state(token: str) -> dict:
    raw = base64.urlsafe_b64decode(token.encode())
    body, sig = raw.rsplit(b".", 1)
    exp_sig = hmac.new(SECRET_KEY.encode(), body, hashlib.sha256).digest()
    if not hmac.compare_digest(sig, exp_sig):
        raise HTTPException(400, "Invalid state")
    payload = json.loads(body.decode())
    if payload.get("exp", 0) < int(time.time()):
        raise HTTPException(400, "State expired")
    return payload

def save_tokens(email: str, token: dict):
    conn = db()
    conn.execute(
        "REPLACE INTO oauth_tokens(email, token_json, created_at) VALUES(?,?,?)",
        (email, json.dumps(token), int(time.time()))
    )
    conn.commit()
    conn.close()

def load_tokens(email: str) -> Optional[dict]:
    conn = db()
    row = conn.execute("SELECT token_json FROM oauth_tokens WHERE email=?", (email,)).fetchone()
    conn.close()
    return json.loads(row["token_json"]) if row else None

def build_creds(email: str) -> Credentials:
    data = load_tokens(email)
    if not data:
        raise HTTPException(401, "Connect Gmail first")
    creds = Credentials(
        token=data.get("access_token"),
        refresh_token=data.get("refresh_token"),
        token_uri=TOKEN_URI,
        client_id=GOOGLE_CLIENT_ID,
        client_secret=GOOGLE_CLIENT_SECRET,
        scopes=SCOPES,
        expiry=None
    )
    if not creds.valid and creds.refresh_token:
        req = GRequest()
        creds.refresh(req)
        # Save rotated token
        save_tokens(email, {
            "access_token": creds.token,
            "refresh_token": creds.refresh_token,
            "scope": " ".join(SCOPES),
            "token_type": "Bearer",
            "expiry": None
        })
    return creds

def gmail_service(email: str):
    creds = build_creds(email)
    return build("gmail", "v1", credentials=creds, cache_discovery=False)

# ---------- OpenAI helpers ----------
def _openai_request(payload: dict) -> str:
    with httpx.Client(timeout=60.0) as client:
        r = client.post(OPENAI_URL, headers={**OPENAI_HEADERS, "Content-Type": "application/json"}, json=payload)
    if r.status_code != 200:
        raise HTTPException(500, f"OpenAI error: {r.text}")
    return r.json()["choices"][0]["message"]["content"]

def call_openai_json(messages: List[Dict[str, str]]) -> dict:
    # Request JSON-formatted output when supported
    payload = {
        "model": OPENAI_MODEL,
        "messages": messages,
        "temperature": 0.2,
        "response_format": {"type": "json_object"}  # best-effort; ignored by some models
    }
    content = _openai_request(payload)
    try:
        return json.loads(content)
    except Exception:
        # Try to salvage JSON
        start, end = content.find("{"), content.rfind("}")
        if start != -1 and end != -1:
            return json.loads(content[start:end+1])
        raise HTTPException(500, "LLM did not return valid JSON")

def call_openai_text(messages: List[Dict[str, str]]) -> str:
    payload = {"model": OPENAI_MODEL, "messages": messages, "temperature": 0.7}
    return _openai_request(payload)

# ---------- Prompts ----------
SYSTEM_PLAN = """You are an autonomous Email Triage Agent for a small business.
Decide labels for each email and draft concise, friendly replies when appropriate.
Focus PRIORITY on paying customers, hot leads, urgent issues. Promotions → PROMOTIONS. Obvious scams → SPAM.

Return strict JSON:
{
  "summary": "string",
  "actions": [
    {"action":"label_email","email_id":"...","label":"PRIORITY|PROMOTIONS|SPAM|OTHER"},
    {"action":"draft_reply","email_id":"...","guidance":"one-sentence guidance for reply"}
  ]
}
No extra commentary. Keep actions minimal and useful.
"""

# ---------- Gmail utils ----------
def ensure_label(service, user_id: str, name: str) -> str:
    labels = service.users().labels().list(userId=user_id).execute().get("labels", [])
    for lb in labels:
        if lb["name"].upper() == name.upper():
            return lb["id"]
    created = service.users().labels().create(
        userId=user_id,
        body={"name": name, "labelListVisibility": "labelShow", "messageListVisibility": "show"}
    ).execute()
    return created["id"]

def search_emails(service, query: str, max_results=10) -> List[dict]:
    ids = service.users().messages().list(userId="me", q=query, maxResults=max_results).execute().get("messages", [])
    out = []
    if not ids:
        return out
    for m in ids:
        msg = service.users().messages().get(userId="me", id=m["id"], format="metadata", metadataHeaders=[
            "From","To","Subject","Date"
        ]).execute()
        headers = msg.get("payload", {}).get("headers", [])
        def H(key):
            for h in headers:
                if h["name"].lower() == key.lower(): return h["value"]
            return ""
        out.append({
            "id": msg["id"],
            "from": H("From"),
            "to": H("To"),
            "subject": H("Subject"),
            "date": H("Date"),
            "snippet": msg.get("snippet", "")
        })
    return out

def apply_label(service, email_id: str, label_name: str):
    if label_name.upper() == "SPAM":
        body = {"addLabelIds": ["SPAM"], "removeLabelIds": []}
    elif label_name.upper() == "PROMOTIONS":
        label_id = ensure_label(service, "me", "PROMOTIONS")
        body = {"addLabelIds": [label_id], "removeLabelIds": []}
    elif label_name.upper() == "PRIORITY":
        label_id = ensure_label(service, "me", "PRIORITY")
        body = {"addLabelIds": [label_id], "removeLabelIds": []}
    else:
        label_id = ensure_label(service, "me", label_name)
        body = {"addLabelIds": [label_id], "removeLabelIds": []}
    return service.users().messages().modify(userId="me", id=email_id, body=body).execute()

def llm_compose_reply(from_header: str, subject: str, guidance: str) -> str:
    msgs = [
        {"role":"system","content":"You write concise, friendly, professional emails in US English."},
        {"role":"user","content": f"Draft a short reply.\nFrom: {from_header}\nSubject: {subject}\nGuidance: {guidance}\nConstraints: 120-180 words, clear next step scheduling, sign off as {{Your Business}}."}
    ]
    return call_openai_text(msgs)

def create_draft(service, email_id: str, body_text: str):
    msg = service.users().messages().get(userId="me", id=email_id, format="full").execute()
    thread_id = msg.get("threadId")
    headers = msg.get("payload", {}).get("headers", [])
    def H(key):
        for h in headers:
            if h["name"].lower() == key.lower(): return h["value"]
        return ""
    subject = H("Subject") or ""
    subject = subject if subject.lower().startswith("re:") else f"Re: {subject}"
    raw = f"Subject: {subject}\n\n{body_text}"
    raw_b64 = base64.urlsafe_b64encode(raw.encode()).decode()
    return service.users().drafts().create(userId="me", body={"message": {"raw": raw_b64, "threadId": thread_id}}).execute()

def send_reply_now(service, email_id: str, body_text: str):
    msg = service.users().messages().get(userId="me", id=email_id, format="full").execute()
    thread_id = msg.get("threadId")
    headers = msg.get("payload", {}).get("headers", [])
    def H(key):
        for h in headers:
            if h["name"].lower() == key.lower(): return h["value"]
        return ""
    subject = H("Subject") or ""
    subject = subject if subject.lower().startswith("re:") else f"Re: {subject}"
    raw = f"Subject: {subject}\n\n{body_text}"
    raw_b64 = base64.urlsafe_b64encode(raw.encode()).decode()
    return service.users().messages().send(userId="me", body={"raw": raw_b64, "threadId": thread_id}).execute()

# ---------- API Schemas ----------
class TriageRequest(BaseModel):
    query: str = "in:inbox newer_than:7d"
    max_results: int = 10
    dry_run: bool = True

@app.get("/health")
def health():
    return {"ok": True}

# ---------- Auth Flow ----------
@app.get("/auth/start")
def auth_start():
    if not ALLOWED_EMAIL:
        raise HTTPException(500, "Set ALLOWED_EMAIL")
    state = sign_state({"email": ALLOWED_EMAIL, "exp": int(time.time()) + 600})
    params = {
        "client_id": GOOGLE_CLIENT_ID,
        "redirect_uri": GOOGLE_REDIRECT_URI,
        "response_type": "code",
        "scope": " ".join(SCOPES),
        "access_type": "offline",
        "prompt": "consent",
        "state": state,
        "include_granted_scopes": "true"
    }
    return RedirectResponse(f"{AUTH_URI}?{urlencode(params)}")

def _b64url_decode_to_json(segment: str) -> dict:
    # Proper base64url padding
    padding = '=' * (-len(segment) % 4)
    return json.loads(base64.urlsafe_b64decode(segment + padding).decode())

@app.get("/auth/callback")
async def auth_callback(request: Request):
    code  = request.query_params.get("code")
    state = request.query_params.get("state")
    if not code or not state:
        raise HTTPException(400, "Missing code/state")
    payload = verify_state(state)
    data = {
        "code": code,
        "client_id": GOOGLE_CLIENT_ID,
        "client_secret": GOOGLE_CLIENT_SECRET,
        "redirect_uri": GOOGLE_REDIRECT_URI,
        "grant_type": "authorization_code"
    }
    async with httpx.AsyncClient(timeout=60.0) as client:
        r = await client.post(TOKEN_URI, data=data)
    if r.status_code != 200:
        raise HTTPException(400, f"Token exchange failed: {r.text}")
    token = r.json()
    id_token = token.get("id_token")
    try:
        parts = id_token.split(".")
        claims = _b64url_decode_to_json(parts[1])
    except Exception:
        raise HTTPException(400, "Failed to decode id_token")
    if claims.get("email") != ALLOWED_EMAIL:
        raise HTTPException(403, "This app is restricted to a specific account")
    save_tokens(ALLOWED_EMAIL, token)
    return JSONResponse({"ok": True, "connected": ALLOWED_EMAIL})

# ---------- Agent ----------
@app.post("/agent/triage")
def agent_triage(req: TriageRequest):
    svc = gmail_service(ALLOWED_EMAIL)
    msgs = search_emails(svc, req.query, req.max_results)

    compact = [{"id":m["id"], "from":m["from"], "subject":m["subject"], "snippet":m["snippet"]} for m in msgs]
    plan = call_openai_json([
        {"role":"system","content": SYSTEM_PLAN},
        {"role":"user","content": "Here are recent emails (array of JSON objects):\n" + json.dumps(compact)}
    ])

    actions = plan.get("actions", [])
    results = []
    for a in actions:
        try:
            if a.get("action") == "label_email":
                if req.dry_run:
                    results.append({"ok": True, "dry_run": True, "action": a})
                else:
                    apply_label(svc, a["email_id"], a["label"])
                    results.append({"ok": True, "action": a})
            elif a.get("action") == "draft_reply":
                msg = next((m for m in msgs if m["id"] == a["email_id"]), None)
                from_header = msg["from"] if msg else ""
                subject = msg["subject"] if msg else ""
                body_text = llm_compose_reply(from_header, subject, a["guidance"])
                if req.dry_run:
                    results.append({"ok": True, "dry_run": True, "action": a, "preview": body_text[:200]})
                else:
                    if AUTO_SEND:
                        send_reply_now(svc, a["email_id"], body_text)
                        results.append({"ok": True, "action": a, "sent": True})
                    else:
                        draft = create_draft(svc, a["email_id"], body_text)
                        results.append({"ok": True, "action": a, "draftId": draft.get("id")})
        except Exception as e:
            results.append({"ok": False, "action": a, "error": str(e)})

    return {
        "summary": plan.get("summary", ""),
        "inspected": len(msgs),
        "dry_run": req.dry_run,
        "auto_send": AUTO_SEND,
        "actions": actions,
        "results": results
    }

@app.get("/cron/triage")
def cron_triage():
    return agent_triage(TriageRequest())
