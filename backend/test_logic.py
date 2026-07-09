"""
Quick offline sanity check for the pure scoring/flagging logic (no model
loading, no audio, no network needed). Run: python test_logic.py
"""
import sys
sys.path.insert(0, ".")

from scoring import prob_to_confidence, flag_for, build_summary_rule_based

# --- prob_to_confidence ---
assert prob_to_confidence(1.0) == 100
assert prob_to_confidence(0.0) == 0
assert prob_to_confidence(0.5) == 50
assert prob_to_confidence(1.5) == 100  # clamps
assert prob_to_confidence(-0.5) == 0   # clamps

# --- flag_for ---
assert flag_for(0.9) == "ok"
assert flag_for(0.6) == "unclear"
assert flag_for(0.3) == "mispronounced"

# --- build_summary_rule_based ---
no_flags = build_summary_rule_based([], 95)
assert "Clear" in no_flags

flags = [{"word": "pronunciation", "confidence": 40, "flag": "mispronounced"}]
summary = build_summary_rule_based(flags, 62)
assert "62/100" in summary
assert "pronunciation" in summary

print("All logic checks passed.")
