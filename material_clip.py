from transformers import CLIPModel, CLIPProcessor
from PIL import Image
import torch

MATERIALS = ["wood", "metal", "glass", "plastic", "fabric",
             "leather", "ceramic tile", "stone", "paper or cardboard", "rubber"]

model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

def classify(image_path):
    image = Image.open(image_path).convert("RGB")
    prompts = [f"a close-up photo of a surface made of {m}" for m in MATERIALS]
    inputs = processor(text=prompts, images=image, return_tensors="pt", padding=True)
    with torch.no_grad():
        probs = model(**inputs).logits_per_image.softmax(dim=1)[0]
    ranked = sorted(zip(MATERIALS, probs.tolist()), key=lambda x: -x[1])
    return ranked

if __name__ == "__main__":
    import sys
    for name, p in classify(sys.argv[1])[:3]:
        print(f"{name}: {p:.1%}")