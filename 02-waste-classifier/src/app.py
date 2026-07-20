"""Gradio demo for the trained waste classifier."""

from pathlib import Path

import gradio as gr
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

OUT = Path(__file__).resolve().parents[1] / "outputs"
CKPT = OUT / "best.pt"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

tf = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
)


def load_model():
    ckpt = torch.load(CKPT, map_location=DEVICE, weights_only=False)
    classes = ckpt["classes"]
    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(classes))
    model.load_state_dict(ckpt["model"])
    model.to(DEVICE).eval()
    return model, classes


MODEL, CLASSES = load_model()


@torch.no_grad()
def predict(img: Image.Image):
    x = tf(img.convert("RGB")).unsqueeze(0).to(DEVICE)
    probs = torch.softmax(MODEL(x), dim=1)[0]
    return {CLASSES[i]: float(probs[i]) for i in range(len(CLASSES))}


demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil"),
    outputs=gr.Label(num_top_classes=3),
    title="Waste Image Classifier",
    description="Upload an image to classify waste type.",
)

if __name__ == "__main__":
    examples = []
    val_root = Path(__file__).resolve().parents[1] / "data" / "raw" / "val"
    for cls in ("plastic", "glass", "paper"):
        folder = val_root / cls
        if folder.exists():
            files = sorted(folder.glob("*"))
            if files:
                examples.append(str(files[0]))

    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        examples=examples or None,
    )
