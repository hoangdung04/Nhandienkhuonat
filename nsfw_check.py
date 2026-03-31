from PIL import Image
from transformers import pipeline

img = Image.open("Screenshot 2025-06-03 215631.png")

classifier = pipeline("image-classification", model="Falconsai/nsfw_image_detection")

result = classifier(img)

for r in result:
    print(f"Label: {r['label']}, Score: {r['score']:0.4f}")
