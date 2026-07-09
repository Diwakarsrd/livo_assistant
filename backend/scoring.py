"""Pure, dependency-free scoring/flagging logic — kept separate from main.py
so it can be unit-tested without installing fastapi/faster-whisper/torch."""

FLAG_MISPRONOUNCED_BELOW = 0.55
FLAG_UNCLEAR_BELOW = 0.75


def prob_to_confidence(p: float) -> int:
    p = max(0.0, min(1.0, p))
    return round(p * 100)


def flag_for(prob: float) -> str:
    if prob < FLAG_MISPRONOUNCED_BELOW:
        return "mispronounced"
    if prob < FLAG_UNCLEAR_BELOW:
        return "unclear"
    return "ok"


def build_summary_rule_based(flagged_words: list[dict], overall: int) -> str:
    if not flagged_words:
        return "Clear, confident delivery with no words flagged for pronunciation issues."
    words_list = ", ".join(f'"{w["word"]}"' for w in flagged_words[:6])
    return (
        f"Overall pronunciation score: {overall}/100. "
        f"{len(flagged_words)} word(s) were flagged as unclear or likely "
        f"mispronounced, including: {words_list}. Slow down and over-enunciate "
        f"these sounds, then re-record to check improvement."
    )


def compute_overall_score(words: list[dict]) -> int:
    if not words:
        return 0
    avg_conf = sum(w["confidence"] for w in words) / len(words)
    flagged_ratio_penalty = 100 * (
        sum(1 for w in words if w["flag"] != "ok") / len(words)
    ) * 0.4
    return round(max(0, min(100, avg_conf - flagged_ratio_penalty)))
