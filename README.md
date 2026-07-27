# EdgeSort

A small live demo: point a webcam at recyclable material, get a real-time
classification, a no-code rule layer that fires alerts, and an LLM-powered
plain-language summary of what's been seen.

Built as a portfolio piece — the architecture deliberately mirrors a
real edge-AI computer vision product: live inference, a configurable rule
layer instead of hardcoded logic, and a dashboard non-technical people can
read.

## Why CLIP zero-shot instead of a trained model

For a same-day build, training a custom CNN means downloading a dataset,
writing a training loop, and tuning it — hours you may not have. CLIP
zero-shot classification gets a working classifier with no dataset and no
training: it compares the camera frame against a handful of text prompts
("a photo of plastic in a recycling bin") and scores the best match. It's
a legitimate, modern technique (vision-language models are increasingly
used exactly this way for fast prototyping), and it's swappable later —
see "v2" below.

## Run it

```bash
cd edgesort
python3 -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-...   # optional — falls back to raw stats if unset
uvicorn main:app --reload
```

Open `http://localhost:8000`, allow camera access, point it at something.
First run downloads the CLIP weights (~600MB), so do that _before_ the demo,
not during it.

### Docker

```bash
docker build -t edgesort .
docker run -p 8000:8000 -e ANTHROPIC_API_KEY=sk-... edgesort
```

## Architecture

```
Webcam (browser) --JPEG frame, ~1.5s interval--> POST /classify
   -> CLIP zero-shot scoring against category prompts
   -> logged to SQLite
   -> evaluated against user-defined rules
   -> result + any triggered rule returned to dashboard
Dashboard polls /detections and /rules; "Summarize" calls /summary,
which sends recent log counts to Claude and returns a plain-language summary.
```

## How this maps to a real edge deployment

This runs on a laptop CPU for the demo. On something like an Nvidia
Jetson Orin NX, the same shape applies: camera in, model inference
on-device (no cloud round-trip for the classification step), rules
evaluated locally, and only the dashboard/summary layer needs network
access. The rule engine here is intentionally just JSON rows in SQLite —
that's the no-code part: a non-engineer can add "if class=X and
confidence>Y, alert" without touching code.

## v2 — if there's more time later

The original scope for this project was a fine-tuned classifier instead
of zero-shot:

- Train MobileNetV3-Small or EfficientNet-Lite0 on TrashNet (6 classes,
  github.com/garythung/trashnet) or the Kaggle "Garbage Classification"
  set, using transfer learning.
- Export to ONNX, benchmark CPU latency (~100ms/frame target), optionally
  quantize to int8.
- Swap `classifier.py`'s `ZeroShotClassifier` for an `onnxruntime`
  inference wrapper — the rest of the system (FastAPI, rules, dashboard,
  LLM summary) doesn't need to change.
- Rebuild the dashboard in Next.js instead of static HTML, if the team
  cares about seeing that specific stack.

That version is more "real" for production but isn't needed to prove the
concept.

## Known limitations (worth saying out loud, not hiding)

- CLIP zero-shot accuracy on close-up, awkwardly-lit objects is decent
  but not production-grade — good enough to demo convincingly, not to
  deploy.
- Polling every 1.5s, not a true streaming pipeline — fine for a demo,
  would move to a websocket for continuous throughput.
- No auth, no multi-camera support — out of scope for a portfolio piece.
