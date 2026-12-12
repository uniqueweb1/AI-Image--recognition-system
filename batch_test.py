import os
from material_clip import classify

exts = (".jpg", ".jpeg", ".png")
for f in sorted(os.listdir(".")):
    if f.lower().endswith(exts):
        top3 = classify(f)[:3]
        print(f"\n{f}")
        for name, p in top3:
            print(f"   {name}: {p:.1%}")