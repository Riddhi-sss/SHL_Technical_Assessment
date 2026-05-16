# SHL assessment recommender

Take-home API: chat your way from a vague hiring ask to a shortlist of SHL Individual Test Solutions.

## Setup

```bash
pip install -r requirements.txt
python scripts/fix_catalog.py    # only needed once on the raw JSON
set PYTHONPATH=.
python -m uvicorn app.main:app --reload --port 8000
```

Groq key in `.env` is optional — heuristics + BM25 work without it; the LLM path helps on messier conversations.

## Endpoints

- `GET /health` → `{"status": "ok"}`
- `POST /chat` → `{ reply, recommendations[], end_of_conversation }`  
  See assignment PDF for the exact request/response shape.

## Sanity check on sample traces

```bash
python scripts/evaluate.py http://127.0.0.1:8000
```

Catalog + sample chats: links in the assignment PDF (`shl_product_catalog.json`, `sample_conversations.zip`).

Design notes: [APPROACH.md](APPROACH.md)
