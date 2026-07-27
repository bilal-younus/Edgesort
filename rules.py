"""
Tiny rule engine — the "no-code config layer" piece of the demo.
Rules are plain rows (label, min_confidence, action), no code required
to add one. Evaluated against every classification result.
"""

from db import list_rules


def evaluate(label: str, confidence: float):
    triggered = []
    for rule_id, rule_label, min_confidence, action in list_rules():
        if rule_label == label and confidence >= min_confidence:
            triggered.append({"rule_id": rule_id, "label": label, "action": action})
    return triggered
