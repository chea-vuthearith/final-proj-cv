import io
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn
import timm

LABELS = [
    "Actinic Keratoses",
    "Basal Cell Carcinoma",
    "Benign Keratosis",
    "Dermatofibroma",
    "Melanoma",
    "Melanocytic Nevi",
    "Vascular Lesions",
]

RISK_LEVELS = {
    "Actinic Keratoses": "Low Risk",
    "Basal Cell Carcinoma": "Medium Risk",
    "Benign Keratosis": "Benign",
    "Dermatofibroma": "Benign",
    "Melanoma": "High Risk",
    "Melanocytic Nevi": "Benign",
    "Vascular Lesions": "Low Risk",
}

# HAM10000 normalization stats (matches training notebook)
HAM_MEAN = [0.763, 0.546, 0.570]
HAM_STD = [0.141, 0.152, 0.169]

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

model = None
transform = None


def resize_to_square(img, size):
    w, h = img.size
    if w < h:
        new_w = size
        new_h = int(h * (size / w))
    else:
        new_h = size
        new_w = int(w * (size / h))
    img = img.resize((new_w, new_h), Image.BILINEAR)

    left = (new_w - size) // 2
    top = (new_h - size) // 2
    return img.crop((left, top, left + size, top + size))


def get_transform(img_size):
    return transforms.Compose(
        [
            transforms.Lambda(lambda img: resize_to_square(img, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=HAM_MEAN, std=HAM_STD),
        ]
    )


def build_model(
    num_classes: int, backbone: str = "efficientnet_b3", dropout: float = 0.3
) -> nn.Module:
    """Recreate the exact architecture used in training."""
    m = timm.create_model(backbone, pretrained=False, num_classes=0)  # headless
    in_features = m.num_features
    m.classifier = nn.Sequential(
        nn.Dropout(dropout),
        nn.Linear(in_features, 512),
        nn.ReLU(),
        nn.Dropout(dropout / 2),
        nn.Linear(512, num_classes),
    )
    return m


def load_model():
    global model, transform

    transform = get_transform(224)

    try:
        checkpoint = torch.load("model/model.pth", map_location="cpu")

        # Use metadata saved in the checkpoint when available
        backbone = checkpoint.get("backbone", "efficientnet_b3")
        num_classes = checkpoint.get("num_classes", 7)
        img_size = checkpoint.get("img_size", 224)

        # Rebuild transform with aspect-ratio-preserving center crop
        nonlocal_transform = get_transform(img_size)
        transform = nonlocal_transform

        model = build_model(num_classes, backbone=backbone)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()

        val_acc = checkpoint.get("val_acc")
        acc_str = f"  val_acc={val_acc * 100:.2f}%" if val_acc is not None else ""
        print(f"Model loaded: {backbone}, {num_classes} classes{acc_str}")

    except FileNotFoundError:
        print("WARNING: model/skin_cancer_model.pth not found — running in demo mode.")
        model = None


load_model()


@app.get("/")
def root():
    return {
        "message": "Skin Cancer Classification API",
        "model_loaded": model is not None,
    }


@app.get("/health")
def health():
    return {"status": "ok", "model_ready": model is not None}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if model is None:
        raise HTTPException(
            status_code=503, detail="Model not loaded. Check server logs."
        )

    # Validate file type
    if file.content_type not in ("image/jpeg", "image/png", "image/webp"):
        raise HTTPException(
            status_code=400, detail="Only JPEG, PNG, and WebP images are supported."
        )

    contents = await file.read()
    try:
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Could not decode image.")

    tensor = transform(image).unsqueeze(0)  # (1, C, H, W)

    with torch.no_grad():
        logits = model(tensor)
        probabilities = torch.softmax(logits, dim=1).squeeze(0)  # (num_classes,)
        confidence, predicted = probabilities.max(dim=0)

    label = LABELS[predicted.item()]

    # Return full probability distribution alongside the top prediction
    all_probs = {
        LABELS[i]: round(probabilities[i].item(), 4) for i in range(len(LABELS))
    }

    return JSONResponse(
        {
            "label": label,
            "confidence": round(confidence.item(), 4),
            "riskLevel": RISK_LEVELS[label],
            "allProbs": all_probs,
        }
    )


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
