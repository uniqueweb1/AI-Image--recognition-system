from transformers import CLIPModel, CLIPProcessor
from PIL import Image
import torch

MATERIALS = {
    "wood": ["wood", "wooden surface", "wood grain"],
    "metal": ["metal", "shiny metal surface", "steel or aluminium"],
    "glass": ["glass", "transparent glass", "a glass surface"],
    "plastic": ["plastic", "a plastic object", "hard molded plastic"],
    "fabric": ["fabric", "woven cloth", "textile"],
    "leather": ["leather", "a leather surface"],
    "ceramic tile": ["ceramic tile", "glazed tile", "porcelain tile"],
    "stone": ["stone", "marble or granite", "a rock surface"],
    "paper or cardboard": ["paper", "cardboard", "a paper surface"],
    "rubber": ["rubber", "a black rubber surface"],
}

MODEL_NAME = "openai/clip-vit-base-patch32"

model = CLIPModel.from_pretrained(MODEL_NAME)
processor = CLIPProcessor.from_pretrained(MODEL_NAME)
model.eval()


def _text_features():
    feats = []
    for names in MATERIALS.values():
        prompts = [f"a close-up photo of {n}" for n in names]
        inputs = processor(text=prompts, return_tensors="pt", padding=True)
        with torch.no_grad():
            pooled = model.text_model(**inputs).pooler_output
            f = model.text_projection(pooled)
        f = f / f.norm(dim=-1, keepdim=True)
        f = f.mean(dim=0)
        feats.append(f / f.norm())
    return torch.stack(feats)


TEXT = _text_features()
LABELS = list(MATERIALS.keys())


def classify(image):
    """Accepts a file path (str) or a PIL image (e.g. from a live camera)."""
    if isinstance(image, str):
        image = Image.open(image)
    image = image.convert("RGB")
    inputs = processor(images=image, return_tensors="pt")
    with torch.no_grad():
        pooled = model.vision_model(pixel_values=inputs["pixel_values"]).pooler_output
        img = model.visual_projection(pooled)
    img = img / img.norm(dim=-1, keepdim=True)
    probs = (100 * img @ TEXT.T).softmax(dim=-1)[0]
    return sorted(zip(LABELS, probs.tolist()), key=lambda x: -x[1])


if __name__ == "__main__":
    import sys

    for name, p in classify(sys.argv[1])[:3]:
        print(f"{name}: {p:.1%}")