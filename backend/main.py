"""
Livo AI — Pronunciation Assessment Backend
============================================
Accepts a short (30-45s) English audio clip, transcribes it with
faster-whisper, derives a pronunciation score + per-word flags from
ASR decoding confidence, and (optionally) asks an LLM to explain the
flagged words in plain language.

Privacy-by-design: the uploaded audio is written to a temp file only
for the duration of processing and is deleted (best-effort, in a
`finally` block) before the response is returned. Nothing is persisted
to disk, a database, or logs. See ARCHITECTURE.md for the full DPDP
compliance write-up.
"""

import os
import uuid
import tempfile
from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

from scoring import (
    prob_to_confidence,
    flag_for,
    build_summary_rule_based,
    compute_overall_score,
    FLAG_MISPRONOUNCED_BELOW,
    FLAG_UNCLEAR_BELOW,
)

# --- Config -----------------------------------------------------------------

MIN_DURATION_SEC = 30
MAX_DURATION_SEC = 45
WHISPER_MODEL_SIZE = os.environ.get("WHISPER_MODEL_SIZE", "base.en")
WHISPER_DEVICE = os.environ.get("WHISPER_DEVICE", "cpu")
WHISPER_COMPUTE_TYPE = os.environ.get("WHISPER_COMPUTE_TYPE", "int8")
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
ALLOWED_ORIGINS = os.environ.get("ALLOWED_ORIGINS", "*")

_model = None  # lazy-loaded faster-whisper model


def get_model():
    global _model
    if _model is None:
        from faster_whisper import WhisperModel
        _model = WhisperModel(
            WHISPER_MODEL_SIZE,
            device=WHISPER_DEVICE,
            compute_type=WHISPER_COMPUTE_TYPE,
        )
    return _model


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Warm the model at startup so the first real request isn't slow,
    # and so we fail fast at boot if the model can't be loaded.
    get_model()
    yield


app = FastAPI(title="Livo AI Pronunciation Assessment", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in ALLOWED_ORIGINS.split(",")],
    allow_credentials=False,
    allow_methods=["POST", "GET", "OPTIONS"],
    allow_headers=["*"],
)


# --- Schemas ------------------------------------------------------------

class WordResult(BaseModel):
    word: str
    start: float
    end: float
    confidence: float          # 0-100, higher = clearer
    flag: str                  # "ok" | "unclear" | "mispronounced"
    note: str | None = None    # short explanation, filled in by the LLM step


class AnalyzeResponse(BaseModel):
    transcript: str
    duration_sec: float
    overall_score: int         # 0-100
    words: list[WordResult]
    summary: str
    llm_used: bool


# --- Helpers ------------------------------------------------------------

def get_audio_duration(path: str) -> float:
    """Uses ffprobe (ships with ffmpeg) so we support webm/mp3/wav/m4a alike."""
    import subprocess
    import json as _json

    result = subprocess.run(
        [
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "json", path,
        ],
        capture_output=True, text=True, check=True,
    )
    data = _json.loads(result.stdout)
    return float(data["format"]["duration"])


def try_llm_explanations(transcript: str, flagged_words: list[dict]) -> tuple[list[dict], str, bool]:
    """
    Optional step: ask Claude to give a one-line, plain-English note per
    flagged word plus a short overall summary. Degrades gracefully (returns
    rule-based notes) if no API key is configured or the call fails, so the
    core product never depends on this being available.
    """
    if not ANTHROPIC_API_KEY or not flagged_words:
        return flagged_words, "", False

    try:
        import anthropic

        client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        word_list = "\n".join(
            f'- "{w["word"]}" (confidence {w["confidence"]}/100, flagged as {w["flag"]})'
            for w in flagged_words
        )
        prompt = (
            "You are a pronunciation coach. A speech-to-text engine transcribed "
            "the sentence below and flagged some words as unclear or likely "
            "mispronounced, based on low decoding confidence.\n\n"
            f'Full transcript: "{transcript}"\n\n'
            f"Flagged words:\n{word_list}\n\n"
            "For each flagged word, write ONE short phrase (under 10 words) "
            "giving the most likely reason (e.g. 'unclear vowel sound', "
            "'word ran together with next word', 'dropped ending consonant'). "
            "Then write a 2-sentence overall summary for the learner. "
            "Respond ONLY as JSON: "
            '{"notes": {"word": "reason", ...}, "summary": "..."}'
        )
        resp = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=500,
            messages=[{"role": "user", "content": prompt}],
        )
        text = "".join(b.text for b in resp.content if hasattr(b, "text"))
        import json as _json
        import re
        match = re.search(r"\{.*\}", text, re.DOTALL)
        parsed = _json.loads(match.group(0)) if match else {}
        notes = parsed.get("notes", {})
        summary = parsed.get("summary", "")

        for w in flagged_words:
            if w["word"] in notes:
                w["note"] = notes[w["word"]]
        return flagged_words, summary, True
    except Exception:
        # Any failure (no network, bad key, parse error) — silently fall
        # back to the rule-based path. Never let this break the request.
        return flagged_words, "", False


# --- Routes ---------------------------------------------------------------

@app.get("/health")
def health():
    return {"status": "ok"}


# Serve the single-page frontend from the same service so the whole app
# lives at one public URL with no CORS setup required.
_FRONTEND_DIR = os.path.join(os.path.dirname(__file__), "static")
if os.path.isdir(_FRONTEND_DIR):
    app.mount("/assets", StaticFiles(directory=_FRONTEND_DIR), name="assets")

    @app.get("/")
    def index():
        return FileResponse(os.path.join(_FRONTEND_DIR, "index.html"))


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(400, "No file uploaded.")

    suffix = os.path.splitext(file.filename)[1] or ".webm"
    tmp_path = os.path.join(tempfile.gettempdir(), f"{uuid.uuid4().hex}{suffix}")

    try:
        contents = await file.read()
        if len(contents) == 0:
            raise HTTPException(400, "Empty file.")
        if len(contents) > 15 * 1024 * 1024:  # 15MB safety cap
            raise HTTPException(400, "File too large. Please upload a short clip (30-45s).")

        with open(tmp_path, "wb") as f:
            f.write(contents)

        try:
            duration = get_audio_duration(tmp_path)
        except Exception:
            raise HTTPException(400, "Could not read audio file. Please upload a valid audio recording.")

        if duration < MIN_DURATION_SEC - 2 or duration > MAX_DURATION_SEC + 2:
            raise HTTPException(
                400,
                f"Recording must be {MIN_DURATION_SEC}-{MAX_DURATION_SEC} seconds long "
                f"(got {duration:.1f}s).",
            )

        model = get_model()
        segments, _info = model.transcribe(
            tmp_path,
            language="en",
            word_timestamps=True,
            vad_filter=True,
        )
        segments = list(segments)

        words: list[dict] = []
        for seg in segments:
            for w in (seg.words or []):
                prob = w.probability if w.probability is not None else 0.5
                words.append({
                    "word": w.word.strip(),
                    "start": round(w.start, 2),
                    "end": round(w.end, 2),
                    "confidence": prob_to_confidence(prob),
                    "flag": flag_for(prob),
                    "note": None,
                })

        if not words:
            raise HTTPException(400, "No speech detected in the recording.")

        transcript = " ".join(w["word"] for w in words)
        overall = compute_overall_score(words)

        flagged_words = [w for w in words if w["flag"] != "ok"]
        flagged_words, llm_summary, llm_used = try_llm_explanations(transcript, flagged_words)

        summary = llm_summary or build_summary_rule_based(flagged_words, overall)

        return AnalyzeResponse(
            transcript=transcript,
            duration_sec=round(duration, 2),
            overall_score=overall,
            words=[WordResult(**w) for w in words],
            summary=summary,
            llm_used=llm_used,
        )
    finally:
        # Best-effort deletion — audio never persists beyond this request.
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
