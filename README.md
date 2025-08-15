# Gmail Triage Agent (FastAPI + Gmail API + OpenAI)

## Files
- app.py – FastAPI app with OAuth, triage, and reply drafting
- requirements.txt – Python dependencies
- Procfile – Web process for deployment
- .env.example – Copy to .env and fill values

## Quickstart (Local)
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # fill with your keys
uvicorn app:app --reload
# Open http://localhost:8000/auth/start in your browser, approve Gmail
curl -X POST http://localhost:8000/agent/triage -H "Content-Type: application/json" -d '{"dry_run": true}'
```

## Deploy (Railway)
- Push these files to a GitHub repo
- Railway → New Project → Deploy from GitHub → select repo
- Add env vars (same as .env, but GOOGLE_REDIRECT_URI must be your Railway URL + /auth/callback)
- Redeploy → Open /auth/start → approve
- Test POST /agent/triage
