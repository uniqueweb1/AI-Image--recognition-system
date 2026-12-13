import json
from material_clip import LABELS, TEXT  # same prompts and model as the Python app

data = {
    "labels": LABELS,
    "embeddings": [[round(x, 5) for x in row] for row in TEXT.tolist()],
}

with open("materials.json", "w") as f:
    json.dump(data, f)

print(f"Saved materials.json with {len(LABELS)} materials")