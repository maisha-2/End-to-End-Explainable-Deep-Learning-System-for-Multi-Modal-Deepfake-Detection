from pathlib import Path
import torch
import timm
from PIL import Image
import torchvision.transforms as transforms

MODEL_PATH = Path("models/best_model_generalized.pth")

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

device = torch.device("cpu")

model = timm.create_model("efficientnet_b0", pretrained=False, num_classes=1)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

def predict_one(img_path):
    img_path = Path(img_path)   # convert string to Path object

    image = Image.open(img_path).convert("RGB")
    x = transform(image).unsqueeze(0)

    with torch.no_grad():
        output = model(x)
        real_prob = torch.sigmoid(output).item()
        fake_prob = 1 - real_prob

    label = "REAL" if real_prob >= 0.5 else "FAKE"
    confidence = real_prob if label == "REAL" else fake_prob

    print("\n===== RESULT =====")
    print(f"Image: {img_path.name}")
    print(f"Real probability: {real_prob:.4f}")
    print(f"Fake probability: {fake_prob:.4f}")
    print(f"Predicted: {label}")
    print(f"Confidence: {confidence:.4f}")

# PASTE EXACT IMAGE PATH HERE
predict_one(r"C:\Users\retaj\OneDrive\Desktop\f.jpg")
