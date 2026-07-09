# Pronunciation Check — Livo AI Assessment

A small end-to-end product: record or upload 30–45s of English speech in the
browser, get back an overall pronunciation score and word-level highlights
for anything that sounded unclear or mispronounced.

**Stack:** FastAPI + faster-whisper (CPU, int8) for transcription and
confidence scoring, optional Claude Haiku call for plain-English
explanations of flagged words, single-file vanilla HTML/JS frontend served
by the same service. No frontend build step, no database.

---

## 1. Run it locally

```bash
cd backend
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# optional — enables the "why" explanations per flagged word.
# Without this, the app still works, just with rule-based summaries.
export ANTHROPIC_API_KEY=sk-ant-...

uvicorn main:app --reload --port 8000
```

Open **http://localhost:8000** — the frontend is served at `/`, the API is
at `/analyze`. Allow microphone access, record 30–45 seconds, or upload a
file, then click **Analyze pronunciation**.

The first request will be slow (~10-30s) while faster-whisper downloads
the `base.en` model (~140MB) to disk on first use. After that it's cached.

To sanity-check the scoring/flagging logic without installing any ML
dependencies at all:

```bash
cd backend
python3 test_logic.py
```

---

## 2. Deploy to a public URL (Render — recommended, free tier)

Render is the easiest free option for a Dockerized Python service that
needs a persistent CPU process (unlike Vercel/Netlify, which are built for
serverless/static and don't suit a warm Whisper model well).

**Steps:**

1. Push this folder to a new GitHub repo:
   ```bash
   git init
   git add .
   git commit -m "Livo AI pronunciation assessment"
   git branch -M main
   git remote add origin https://github.com/Diwakarsrd/livo-pronunciation-check.git
   git push -u origin main
   ```
2. Go to [render.com](https://render.com) → **New +** → **Blueprint** →
   connect the repo. Render will detect `render.yaml` automatically and
   configure the Docker web service for you.
   - If you'd rather do it manually: **New +** → **Web Service** → pick the
     repo → Runtime: **Docker** → Dockerfile path: `backend/Dockerfile` →
     Docker context: `backend`.
3. Under **Environment**, add `ANTHROPIC_API_KEY` (optional — for the LLM
   explanation step; get one from console.anthropic.com if you want it).
4. Deploy. Free tier build takes a few minutes (installs `faster-whisper`
   + downloads the model on first request). Render gives you a URL like
   `https://livo-pronunciation-check.onrender.com` — that's it, frontend
   and backend both live there.

**Note on Render's free tier:** the service spins down after ~15 min of
inactivity and takes ~30-60s to wake up on the next request. For a graded
assessment, open the link yourself a minute before the reviewer is
expected to, or upgrade to a paid instance ($7/mo) to avoid cold starts.

### Alternative hosts
- **Railway** — same Dockerfile works as-is, similarly easy, no cold-start
  on paid plans.
- **Fly.io** — `fly launch` in the `backend/` folder picks up the
  Dockerfile automatically; good if you want a region close to India
  (`fly launch --region bom`).

---

## 3. Project structure

```
livo-pronunciation/
├── backend/
│   ├── main.py           # FastAPI app: /analyze, /health, serves frontend
│   ├── scoring.py         # pure scoring/flagging logic (independently tested)
│   ├── test_logic.py      # dependency-free unit tests for scoring.py
│   ├── requirements.txt
│   ├── Dockerfile
│   └── static/
│       └── index.html    # frontend, identical to /frontend/index.html
│                          # but with a same-origin API_BASE
├── frontend/
│   └── index.html         # standalone copy, for deploying frontend
│                          # separately (e.g. Vercel) if you ever split hosts
├── render.yaml            # one-click Render blueprint
└── ARCHITECTURE.md         # system design + DPDP compliance write-up
```

---

## 4. How scoring works (short version — full detail in ARCHITECTURE.md)

There's no reference script for the speaker to read, so classic
forced-alignment/phoneme-comparison scoring (which needs "expected"
phonemes to compare against) doesn't directly apply. Instead:

1. faster-whisper decodes the audio and reports a **per-word probability**
   (derived from token logprobs during beam search).
2. Words below 0.75 confidence are flagged **"unclear"**; below 0.55,
   **"mispronounced"** — low ASR confidence on a word is a well-established
   proxy for unclear articulation in CAPT (computer-assisted pronunciation
   training) literature, even without ground truth.
3. Overall score = average word confidence, penalized by the fraction of
   flagged words.
4. If an `ANTHROPIC_API_KEY` is set, Claude reviews the flagged words in
   context and writes a one-line "likely reason" for each (e.g. "dropped
   ending consonant") plus a 2-sentence summary. Without a key, this falls
   back to a deterministic, rule-based summary — the app never depends on
   the LLM step being available.
