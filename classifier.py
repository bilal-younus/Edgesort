"""
Note: transformers>=5.0 changed get_text_features()/get_image_features()
to return a BaseModelOutputWithPooling instead of a bare tensor. The
pooler_output field on that object is already the projected embedding
(transformers applies text_projection/visual_projection internally before
returning), so we just need to unwrap it — not re-project it.
"""

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

CATEGORIES = ["cardboard", "glass", "metal", "paper", "plastic", "contaminated waste"]
PROMPTS = [f"a photo of {c} in a recycling bin" for c in CATEGORIES]


def _unwrap(output):
    """CLIPModel.get_text_features/get_image_features return a bare tensor
    in transformers<5.0, or a BaseModelOutputWithPooling in >=5.0 (whose
    pooler_output is the already-projected embedding)."""
    if isinstance(output, torch.Tensor):
        return output
    return output.pooler_output


class ZeroShotClassifier:
    def __init__(self, model_name: str = "openai/clip-vit-base-patch32", device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CLIPModel.from_pretrained(model_name).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(model_name)

        text_inputs = self.processor(text=PROMPTS, return_tensors="pt", padding=True).to(self.device)
        with torch.no_grad():
            text_features = _unwrap(self.model.get_text_features(**text_inputs))
            self.text_features = text_features / text_features.norm(dim=-1, keepdim=True)

    @torch.no_grad()
    def classify(self, image: Image.Image):
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        image_features = _unwrap(self.model.get_image_features(**inputs))
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)

        logit_scale = self.model.logit_scale.exp()
        similarity = logit_scale * (image_features @ self.text_features.T).squeeze(0)
        probs = similarity.softmax(dim=-1).cpu().tolist()

        scores = dict(zip(CATEGORIES, probs))
        label = max(scores, key=scores.get)
        return label, scores[label], scores