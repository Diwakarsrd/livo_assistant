---
title: "Pronunciation Check — System Architecture"
author: "Diwakar Srinivasan"
date: "July 2026"
geometry: margin=2.2cm
fontsize: 10.5pt
---

## 1. Overview

A browser-based app where a user records or uploads 30–45s of English
speech and receives an overall pronunciation score plus word-level
highlights for anything unclear or likely mispronounced. Single Docker
service: FastAPI backend + a static single-page frontend, deployed as one
public URL (no separate frontend host, no CORS surface).

## 2. Components

```
 Browser (index.html, vanilla JS)
   │  MediaRecorder API records webm audio (or file upload)
   │  client-side timer enforces 30-45s before enabling submit
   ▼
 POST /analyze  (multipart/form-data)
   │
   ▼
 FastAPI service (single container)
   ├─ ffprobe          → validates duration server-side (defense in depth)
   ├─ faster-whisper    → transcription + per-word decoding confidence
   │   (base.en, CPU, int8 — CTranslate2 runtime, no GPU needed)
   ├─ scoring.py        → maps confidence → 0-100 score + ok/unclear/
   │                       mispronounced flag per word (pure functions,
   │                       unit-tested independently of the ML stack)
   └─ Claude Haiku       → OPTIONAL: reviews flagged words in context,
       (if API key set)    writes a one-line "likely reason" per word +
                            2-sentence summary. Falls back to a
                            deterministic rule-based summary if unset
                            or if the call fails — the core product
                            never depends on this step.
   │
   ▼
 JSON response → rendered in-browser as a color-coded transcript
 Temp audio file deleted in a `finally` block before the response returns.
```

## 3. Models and APIs, and why

| Choice | Why over the alternative |
|---|---|
| **faster-whisper (CTranslate2, `base.en`, int8, CPU)** | Whisper is the de facto standard for English ASR and ships well-calibrated per-token confidence, which is the signal this whole scoring approach depends on. `faster-whisper` over vanilla `openai-whisper`: 4-5x faster on CPU and a much smaller dependency footprint (no PyTorch required), which matters directly for build time and memory on a free-tier host. `base.en` over `tiny.en`: meaningfully better word-level accuracy for a small latency cost; over `small`/`medium`: those need more RAM than typical free-tier containers give you, and this task doesn't need multilingual support. |
| **ASR confidence as the pronunciation signal, not a wav2vec2 phoneme/GOP model** | See trade-offs below — this was the central design decision. |
| **Claude Haiku, optional** | Used only for the "why" behind a flag, not for scoring itself, so a slower/costlier model isn't justified. Haiku is cheap and fast enough not to meaningfully add to response latency, and the call is wrapped so any failure (no key, no network, malformed JSON) degrades to a rule-based summary rather than breaking the request. |
| **ffprobe (ffmpeg) for duration validation** | ffmpeg is already a hard dependency of faster-whisper's audio decoding, so validating duration with ffprobe adds no new dependency, and it works uniformly across webm/mp3/wav/m4a — unlike format-specific Python libraries. |
| **Single Docker service serving both frontend and API** | Removes an entire class of deployment risk (CORS misconfiguration, two hosts to keep in sync, extra DNS/env-var wiring) for a one-week solo build. The frontend is a static file that could be split out to Vercel later with zero code changes if the two ever need to scale independently. |

## 4. How pronunciation is scored and what gets highlighted

There is no reference script — the user speaks freely, so classic
CAPT (computer-assisted pronunciation training) scoring, which compares
recognized phonemes against an *expected* phoneme sequence for a known
sentence, doesn't directly apply here; there is nothing to compare against.

Instead, the app uses **ASR decoding confidence as a proxy for clarity**:
faster-whisper reports a probability (0–1) for each word during beam
search decoding. A word gets low confidence when the acoustic signal was
genuinely ambiguous — which, in practice, strongly correlates with mumbled,
truncated, or mispronounced speech, even without ground truth to compare
against. Concretely:

- **≥ 0.75** → "ok" (clear)
- **0.55 – 0.75** → "unclear" (borderline — a segment worth a second listen)
- **< 0.55** → "mispronounced" (very likely off)

Overall score = average word confidence, minus a penalty proportional to
the fraction of flagged words (so one or two bad words don't get diluted
into a misleadingly high average across a 40-second clip). If an Anthropic
API key is configured, Claude reviews the flagged words in the sentence
context and writes a short, specific reason per word (e.g. "dropped ending
consonant," "vowel sound unclear") — this is the "LLM judgment" layer on
top of the acoustic signal, used for explanation rather than the score
itself.

## 5. DPDP compliance (Digital Personal Data Protection Act, 2023)

Voice recordings are personal data (and arguably sensitive, since voice
can identify an individual) under the DPDP Act, so the app is built to
minimize what it collects and how long it's kept:

- **Consent**: the frontend requires an explicit checkbox — "I consent to
  my audio being uploaded and processed..." — before the submit button is
  enabled, satisfying the Act's requirement for free, specific, informed
  consent captured *before* processing. In a production version, this
  would link out to a full notice (Section 5) covering purpose, retention,
  and the right to withdraw consent.
- **Storage & retention**: the uploaded file is written to a temp path only
  for the duration of the request and deleted in a `finally` block
  immediately after scoring, whether the request succeeds or fails. No
  audio, transcript, or score is written to a database, object storage, or
  log file — the response is returned directly to the browser and nothing
  persists server-side. This is the strongest retention posture available
  (zero retention) and sidesteps most DPDP storage-limitation obligations
  by simply not storing the data.
- **Data principal rights**: since nothing is retained, there is no stored
  data to correct, port, or erase on request — the "erasure" right is
  satisfied by design rather than by a deletion workflow.
- **Data residency / cross-border transfer**: the MVP is deployed on
  Render's default US region, so raw audio does transit outside India
  during the (few-second) processing window before deletion. The DPDP Act
  permits cross-border transfer except to countries the government
  restricts by notification (none of the relevant hosts are on any such
  list as of this writing), but for a production client-facing version
  handling real user data at volume, the fix is straightforward: redeploy
  the same Docker image to an India region (AWS ap-south-1 via Fly.io/
  Render alternatives, or self-hosted), which keeps processing in-country
  and removes the question entirely.
- **Significant data fiduciary considerations**: not applicable at this
  scale/stage, but worth flagging for production — if this were processing
  voice data at volume for children or at a scale that triggers the "SDF"
  classification, additional obligations (DPIA, data protection officer)
  would apply.

## 6. Trade-offs and what I'd build next

**Trade-off made:** ASR-confidence scoring instead of a proper GOP
(Goodness of Pronunciation) model using forced alignment against expected
phonemes. The latter is more accurate and is what production CAPT tools
(e.g. ELSA, Speechace) actually use, but it needs either (a) a known
reference script — not available here, since speech is free-form — or (b)
a heavier acoustic-phonetic model (e.g. wav2vec2-based phoneme CTC) plus a
G2P (grapheme-to-phoneme) step to generate expected phonemes per word,
which adds a PyTorch + transformers dependency that meaningfully slows
build time and increases memory pressure on a free-tier host. I chose the
lighter, CPU-only path to guarantee the app actually deploys and responds
reliably within the assessment window, and documented the gap rather than
hiding it.

**With another week, in priority order:**
1. **Add phoneme-level GOP scoring** (wav2vec2 phoneme CTC + G2P) as a
   second signal alongside ASR confidence, and blend the two — this is the
   single highest-value accuracy improvement.
2. **Prompt the user with a short reference sentence** to read (rotating
   pool of sentences chosen for common ESL trouble sounds — /θ/, /v/ vs
   /w/, final consonants). This turns the task into an exact-match
   comparison problem, which is both more accurate and easier to explain to
   a learner ("you said 'wery' instead of 'very'").
3. **Move to an India-region host** and add a written DPDP notice + consent
   log (still without persisting audio) for anything beyond a demo.
4. **Persist only scores (not audio)**, opt-in, so a learner can track
   improvement across sessions — this is the one piece of retention that's
   genuinely useful to the end user, so it should be opt-in and separate
   from the zero-retention default.
5. **Streaming feedback** (partial transcript + running score while
   speaking) instead of waiting for the full clip, for a tighter feedback
   loop.
