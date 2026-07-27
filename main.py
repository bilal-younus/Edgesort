import base64
import io
import json
import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from PIL import Image

from classifier import ZeroShotClassifier
import db
import rules as rule_engine

app = FastAPI(title="EdgeSort")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)

db.init_db()
clf = ZeroShotClassifier()


class ImagePayload(BaseModel):
    image_base64: str


class RulePayload(BaseModel):
    label: str
    min_confidence: float
    action: str


@app.post("/classify")
def classify(payload: ImagePayload):
    raw = payload.image_base64.split(",")[-1]
    image = Image.open(io.BytesIO(base64.b64decode(raw))).convert("RGB")

    label, confidence, scores = clf.classify(image)
    db.log_detection(label, confidence, json.dumps(scores))
    triggered = rule_engine.evaluate(label, confidence)

    return {
        "label": label,
        "confidence": confidence,
        "scores": scores,
        "triggered_rules": triggered,
    }


@app.get("/detections")
def get_detections(limit: int = 50):
    rows = db.recent_detections(limit)
    return [{"ts": r[0], "label": r[1], "confidence": r[2]} for r in rows]


@app.get("/rules")
def get_rules():
    rows = db.list_rules()
    return [{"id": r[0], "label": r[1], "min_confidence": r[2], "action": r[3]} for r in rows]


@app.post("/rules")
def create_rule(payload: RulePayload):
    db.add_rule(payload.label, payload.min_confidence, payload.action)
    return {"ok": True}


@app.delete("/rules/{rule_id}")
def remove_rule(rule_id: int):
    db.delete_rule(rule_id)
    return {"ok": True}


@app.post("/summary")
def summary():
    rows = db.recent_detections(50)
    if not rows:
        return {"summary": "No detections logged yet — point the camera at something."}

    counts: dict[str, int] = {}
    for _, label, _confidence in rows:
        counts[label] = counts.get(label, 0) + 1
    stats_text = ", ".join(f"{k}: {v}" for k, v in counts.items())

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        top = max(counts, key=counts.get)
        return {
            "summary": f"(no ANTHROPIC_API_KEY set, showing raw stats) "
            f"Last {len(rows)} detections — {stats_text}. Most common: {top}."
        }

    import anthropic

    client = anthropic.Anthropic(api_key=api_key)
    prompt = (
        f"Detection log counts from a recycling sorting station: {stats_text}. "
        "Write a 2-sentence plain-language summary for a non-technical plant manager."
    )
    message = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=200,
        messages=[{"role": "user", "content": prompt}],
    )
    return {"summary": message.content[0].text}


# Mounted last so explicit API routes above take priority
app.mount("/", StaticFiles(directory="static", html=True), name="static")
