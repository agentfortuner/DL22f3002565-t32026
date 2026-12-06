import json
from pathlib import Path

import gradio as gr
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import cv2

ROOT = Path(__file__).parent
ARTIFACT_DIR = ROOT / "artifacts"
CONFIG_PATH = ARTIFACT_DIR / "config.json"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# The notebook's native input/output grid.
IMAGE_HEIGHT = 128
IMAGE_WIDTH = 800

# These are the four notebook model classes. Keep their layer names aligned
# with the training notebook because state_dict keys must match exactly.
class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.layers(x)


class UNet(nn.Module):
    def __init__(self, input_channels=1, output_channels=4, base_channels=32):
        super().__init__()
        channels = [base_channels, base_channels * 2, base_channels * 4,
                    base_channels * 8, base_channels * 16]
        self.encoders = nn.ModuleList()
        current = input_channels
        for width in channels:
            self.encoders.append(DoubleConv(current, width))
            current = width
        self.pool = nn.MaxPool2d(2)
        self.upconvs = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for i in range(len(channels) - 1, 0, -1):
            self.upconvs.append(nn.ConvTranspose2d(channels[i], channels[i - 1], 2, stride=2))
            self.decoders.append(DoubleConv(channels[i - 1] * 2, channels[i - 1]))
        self.output = nn.Conv2d(channels[0], output_channels, kernel_size=1)

    def forward(self, x):
        skips = []
        for encoder in self.encoders[:-1]:
            x = encoder(x)
            skips.append(x)
            x = self.pool(x)
        x = self.encoders[-1](x)
        for upconv, decoder, skip in zip(self.upconvs, self.decoders, reversed(skips)):
            x = upconv(x)
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = decoder(torch.cat([x, skip], dim=1))
        return self.output(x)


class ResNet34UNet(nn.Module):
    def __init__(self, output_channels=4, input_size=(192, 1216)):
        super().__init__()
        import torchvision.models as models

        self.input_size = input_size
        # The full trained state_dict is loaded below, so pretrained weights
        # are not downloaded again during application startup.
        encoder = models.resnet34(weights=None)
        self.conv1 = encoder.conv1
        self.bn1 = encoder.bn1
        self.relu = encoder.relu
        self.maxpool = encoder.maxpool
        self.layer1 = encoder.layer1
        self.layer2 = encoder.layer2
        self.layer3 = encoder.layer3
        self.layer4 = encoder.layer4

        self.register_buffer("image_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("image_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        self.up3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.decode3 = DoubleConv(256 + 256, 256)
        self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.decode2 = DoubleConv(128 + 128, 128)
        self.up1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.decode1 = DoubleConv(64 + 64, 64)
        self.up0 = nn.ConvTranspose2d(64, 64, kernel_size=2, stride=2)
        self.decode0 = DoubleConv(64 + 64, 64)
        self.final_conv = nn.Sequential(
            DoubleConv(64, 32),
            nn.Conv2d(32, output_channels, kernel_size=1)
        )
        self.cls_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2),
            nn.Linear(512, output_channels)
        )

    def forward_with_cls(self, images):
        original_size = images.shape[-2:]
        images = images.repeat(1, 3, 1, 1)
        images = (images - self.image_mean) / self.image_std
        if self.input_size is not None:
            images = F.interpolate(images, size=self.input_size, mode="bilinear", align_corners=False)
        images = images.contiguous(memory_format=torch.channels_last)

        stem = self.relu(self.bn1(self.conv1(images)))
        enc1 = self.layer1(self.maxpool(stem))
        enc2 = self.layer2(enc1)
        enc3 = self.layer3(enc2)
        enc4 = self.layer4(enc3)

        x = self.up3(enc4)
        x = F.interpolate(x, size=enc3.shape[-2:], mode="bilinear", align_corners=False)
        x = self.decode3(torch.cat([x, enc3], dim=1))
        x = self.up2(x)
        x = F.interpolate(x, size=enc2.shape[-2:], mode="bilinear", align_corners=False)
        x = self.decode2(torch.cat([x, enc2], dim=1))
        x = self.up1(x)
        x = F.interpolate(x, size=enc1.shape[-2:], mode="bilinear", align_corners=False)
        x = self.decode1(torch.cat([x, enc1], dim=1))
        x = self.up0(x)
        x = F.interpolate(x, size=stem.shape[-2:], mode="bilinear", align_corners=False)
        x = self.decode0(torch.cat([x, stem], dim=1))
        x = F.interpolate(x, size=images.shape[-2:], mode="bilinear", align_corners=False)
        seg = self.final_conv(x)
        if self.input_size is not None:
            seg = F.interpolate(seg, size=original_size, mode="bilinear", align_corners=False)
        return seg, self.cls_head(enc4)

    def forward(self, images):
        return self.forward_with_cls(images)[0]


class MiTB4Seg(nn.Module):
    def __init__(self, output_channels=4, input_size=(192, 1216), config_dir=None):
        super().__init__()
        from transformers import SegformerConfig, SegformerForSemanticSegmentation

        self.input_size = input_size
        if config_dir:
            cfg = SegformerConfig.from_pretrained(str(config_dir))
            cfg.num_labels = output_channels
            self.net = SegformerForSemanticSegmentation(cfg)
        else:
            # The exported checkpoint includes the fine-tuned segmentation head.
            # The matching base config is downloaded from the Hugging Face Hub.
            cfg = SegformerConfig.from_pretrained("nvidia/mit-b4")
            cfg.num_labels = output_channels
            self.net = SegformerForSemanticSegmentation(cfg)

        self.register_buffer("image_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("image_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, images):
        original_size = images.shape[-2:]
        x = (images.repeat(1, 3, 1, 1) - self.image_mean) / self.image_std
        if self.input_size is not None:
            x = F.interpolate(x, size=self.input_size, mode="bilinear", align_corners=False)
        logits = self.net(pixel_values=x).logits
        return F.interpolate(logits, size=original_size, mode="bilinear", align_corners=False)


def build_model(model_name, n_classes):
    if model_name == "U-Net":
        return UNet(output_channels=n_classes)
    if model_name == "ResNet34-HR":
        return ResNet34UNet(output_channels=n_classes, input_size=(192, 1216))
    if model_name == "MiT-B4":
        return MiTB4Seg(output_channels=n_classes, input_size=(192, 1216))
    raise ValueError(f"Unsupported model in config: {model_name}")


def load_pipeline():
    if not CONFIG_PATH.exists():
        raise RuntimeError(
            "Missing artifacts/config.json. Export the selected model weights from the Kaggle notebook "
            "and upload the complete artifacts/ folder to this Space."
        )

    config = json.loads(CONFIG_PATH.read_text())
    classes = config["classes"]
    model_entries = config["models"]
    postprocess = config["post_processing"]

    loaded_models = []
    for entry in model_entries:
        model_name = entry["name"]
        checkpoint = ARTIFACT_DIR / entry["checkpoint"]
        if not checkpoint.exists():
            raise RuntimeError(f"Missing model checkpoint: {checkpoint.name}")

        model = build_model(model_name, len(classes))
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        model.to(DEVICE).eval()
        loaded_models.append((model, float(entry["weight"]), model_name))

    return config, classes, postprocess, loaded_models


CONFIG, CLASSES, POSTPROCESS, MODELS = load_pipeline()


def predict_model_tta(model, image_tensor):
    flips = [(), (3,), (2,), (2, 3)]
    total = 0.0
    with torch.inference_mode():
        for dims in flips:
            x = torch.flip(image_tensor, dims) if dims else image_tensor
            with torch.autocast(device_type=DEVICE.type, enabled=(DEVICE.type == "cuda")):
                logits = model(x)
            probs = torch.sigmoid(logits.float())
            total = total + (torch.flip(probs, dims) if dims else probs) / len(flips)
    return total


def preprocess_image(image):
    if image is None:
        raise gr.Error("Please upload an image first.")
    if isinstance(image, Image.Image):
        pil = image.convert("L")
    else:
        pil = Image.fromarray(np.asarray(image)).convert("L")

    original_size = pil.size
    arr = np.asarray(pil)
    resized = cv2.resize(arr, (IMAGE_WIDTH, IMAGE_HEIGHT), interpolation=cv2.INTER_AREA)
    tensor = torch.from_numpy(resized.astype(np.float32) / 255.0)[None, None]
    return tensor.to(DEVICE), original_size


# Notebook post-processing: threshold -> minimum total area -> image-level max-probability gate.
def apply_post_processing(probabilities):
    outputs = []
    for k, class_name in enumerate(CLASSES):
        params = POSTPROCESS[class_name]
        mask = probabilities[:, k] > float(params["thr"])
        keep = mask.flatten(1).sum(1) >= int(params["min_area"])
        gate = float(params["gate"])
        if gate > 0:
            keep = keep & (probabilities[:, k].flatten(1).amax(1) >= gate)
        outputs.append(mask & keep.view(-1, 1, 1))
    return torch.stack(outputs, dim=1)[0].cpu().numpy().astype(np.uint8)


PALETTE = [
    (255, 60, 60),
    (40, 210, 100),
    (50, 130, 255),
    (255, 190, 40),
]


def run_inference(image):
    image_tensor, original_size = preprocess_image(image)

    total_weight = sum(weight for _, weight, _ in MODELS)
    probabilities = None
    for model, weight, _ in MODELS:
        model_probs = predict_model_tta(model, image_tensor)
        probabilities = model_probs * weight if probabilities is None else probabilities + model_probs * weight
    probabilities = probabilities / total_weight

    masks = apply_post_processing(probabilities)
    gray = image_tensor[0, 0].detach().cpu().numpy()
    base = np.stack([gray, gray, gray], axis=-1)
    base = (base * 255).clip(0, 255).astype(np.uint8)

    overlay = base.copy()
    gallery = []
    report = {}

    for index, class_name in enumerate(CLASSES):
        mask = masks[index].astype(bool)
        color = np.array(PALETTE[index % len(PALETTE)], dtype=np.uint8)
        overlay[mask] = (
            0.45 * overlay[mask].astype(np.float32) + 0.55 * color.astype(np.float32)
        ).astype(np.uint8)

        area = int(mask.sum())
        report[class_name] = {
            "detected": bool(area > 0),
            "predicted_pixels": area,
            "threshold": float(POSTPROCESS[class_name]["thr"]),
            "minimum_area": int(POSTPROCESS[class_name]["min_area"]),
            "confidence_gate": float(POSTPROCESS[class_name]["gate"]),
        }

        mask_rgb = np.zeros((*mask.shape, 3), dtype=np.uint8)
        mask_rgb[mask] = color
        gallery.append((mask_rgb, f"{class_name} — {'Detected' if area else 'No defect'}"))

    overlay_pil = Image.fromarray(overlay).resize(original_size, Image.Resampling.NEAREST)
    gallery = [
        (Image.fromarray(item[0]).resize(original_size, Image.Resampling.NEAREST), item[1])
        for item in gallery
    ]

    detected = [name for name, info in report.items() if info["detected"]]
    summary = {
        "selected_pipeline": CONFIG.get("selected_name", "Selected ensemble"),
        "models": [{"name": name, "weight": weight} for _, weight, name in MODELS],
        "detected_classes": detected,
        "class_results": report,
        "input_was_resized_to": f"{IMAGE_WIDTH} × {IMAGE_HEIGHT}",
    }
    return overlay_pil, gallery, summary


with gr.Blocks(title="Industrial Surface Defect Segmentation", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
        # Industrial Surface Defect Segmentation
        Upload a grayscale surface image to identify and segment the four defect categories.
        The application uses the selected Kaggle model pipeline, four-way flip TTA,
        and the validation-tuned class-specific post-processing configuration.
        """
    )
    with gr.Row():
        input_image = gr.Image(type="pil", label="Upload surface image")
        output_overlay = gr.Image(type="pil", label="Predicted defect overlay")
    run_button = gr.Button("Analyze image", variant="primary")
    masks_gallery = gr.Gallery(label="Class-wise segmentation masks", columns=4, height="auto")
    result_json = gr.JSON(label="Detection results")
    run_button.click(
        fn=run_inference,
        inputs=input_image,
        outputs=[output_overlay, masks_gallery, result_json],
    )
    gr.Markdown(
        """
        **Important:** Input images are converted to grayscale and resized to 800 × 128
        to match the notebook's training input dimensions. Predictions are model outputs,
        not a substitute for qualified industrial quality inspection.
        """
    )

if __name__ == "__main__":
    demo.launch()
