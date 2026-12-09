import csv
import io
import json
import time
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


# ------------------------------------------------------------
# App configuration and artifact paths
# ------------------------------------------------------------

st.set_page_config(
    page_title="Industrial Surface Defect Segmentation",
    page_icon="🔬",
    layout="wide",
)

ROOT = Path(__file__).resolve().parent
ARTIFACT_DIR = next(
    (
        folder
        for folder in (ROOT / "artifacts", ROOT.parent / "artifacts")
        if (folder / "config.json").exists()
    ),
    ROOT / "artifacts",
)

CONFIG_PATH = ARTIFACT_DIR / "config.json"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMAGE_HEIGHT = 128
IMAGE_WIDTH = 800

PALETTE = [
    (255, 60, 60),
    (50, 130, 255),
    (40, 210, 100),
    (255, 190, 40),
]


# ------------------------------------------------------------
# Model definitions — retained from the previous Gradio app
# ------------------------------------------------------------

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
        channels = [
            base_channels,
            base_channels * 2,
            base_channels * 4,
            base_channels * 8,
            base_channels * 16,
        ]
        self.encoders = nn.ModuleList()
        current = input_channels
        for width in channels:
            self.encoders.append(DoubleConv(current, width))
            current = width

        self.pool = nn.MaxPool2d(2)
        self.upconvs = nn.ModuleList()
        self.decoders = nn.ModuleList()

        for i in range(len(channels) - 1, 0, -1):
            self.upconvs.append(
                nn.ConvTranspose2d(channels[i], channels[i - 1], 2, stride=2)
            )
            self.decoders.append(
                DoubleConv(channels[i - 1] * 2, channels[i - 1])
            )

        self.output = nn.Conv2d(channels[0], output_channels, kernel_size=1)

    def forward(self, x):
        skips = []
        for encoder in self.encoders[:-1]:
            x = encoder(x)
            skips.append(x)
            x = self.pool(x)

        x = self.encoders[-1](x)

        for upconv, decoder, skip in zip(
            self.upconvs, self.decoders, reversed(skips)
        ):
            x = upconv(x)
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(
                    x,
                    size=skip.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
            x = decoder(torch.cat([x, skip], dim=1))

        return self.output(x)


class ResNet34UNet(nn.Module):
    def __init__(self, output_channels=4, input_size=(192, 1216)):
        super().__init__()
        import torchvision.models as models

        self.input_size = input_size
        encoder = models.resnet34(weights=None)

        self.conv1 = encoder.conv1
        self.bn1 = encoder.bn1
        self.relu = encoder.relu
        self.maxpool = encoder.maxpool
        self.layer1 = encoder.layer1
        self.layer2 = encoder.layer2
        self.layer3 = encoder.layer3
        self.layer4 = encoder.layer4

        self.register_buffer(
            "image_mean",
            torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "image_std",
            torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1),
        )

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
            nn.Conv2d(32, output_channels, kernel_size=1),
        )
        self.cls_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(512, output_channels),
        )

    def forward_with_cls(self, images):
        original_size = images.shape[-2:]
        images = images.repeat(1, 3, 1, 1)
        images = (images - self.image_mean) / self.image_std

        if self.input_size is not None:
            images = F.interpolate(
                images,
                size=self.input_size,
                mode="bilinear",
                align_corners=False,
            )

        images = images.contiguous(memory_format=torch.channels_last)

        stem = self.relu(self.bn1(self.conv1(images)))
        enc1 = self.layer1(self.maxpool(stem))
        enc2 = self.layer2(enc1)
        enc3 = self.layer3(enc2)
        enc4 = self.layer4(enc3)

        x = self.up3(enc4)
        x = F.interpolate(
            x, size=enc3.shape[-2:], mode="bilinear", align_corners=False
        )
        x = self.decode3(torch.cat([x, enc3], dim=1))

        x = self.up2(x)
        x = F.interpolate(
            x, size=enc2.shape[-2:], mode="bilinear", align_corners=False
        )
        x = self.decode2(torch.cat([x, enc2], dim=1))

        x = self.up1(x)
        x = F.interpolate(
            x, size=enc1.shape[-2:], mode="bilinear", align_corners=False
        )
        x = self.decode1(torch.cat([x, enc1], dim=1))

        x = self.up0(x)
        x = F.interpolate(
            x, size=stem.shape[-2:], mode="bilinear", align_corners=False
        )
        x = self.decode0(torch.cat([x, stem], dim=1))

        x = F.interpolate(
            x, size=images.shape[-2:], mode="bilinear", align_corners=False
        )
        seg = self.final_conv(x)

        if self.input_size is not None:
            seg = F.interpolate(
                seg,
                size=original_size,
                mode="bilinear",
                align_corners=False,
            )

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
        else:
            cfg = SegformerConfig.from_pretrained("nvidia/mit-b4")

        cfg.num_labels = output_channels
        self.net = SegformerForSemanticSegmentation(cfg)

        self.register_buffer(
            "image_mean",
            torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "image_std",
            torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1),
        )

    def forward(self, images):
        original_size = images.shape[-2:]
        x = (images.repeat(1, 3, 1, 1) - self.image_mean) / self.image_std

        if self.input_size is not None:
            x = F.interpolate(
                x,
                size=self.input_size,
                mode="bilinear",
                align_corners=False,
            )

        logits = self.net(pixel_values=x).logits
        return F.interpolate(
            logits,
            size=original_size,
            mode="bilinear",
            align_corners=False,
        )


def build_model(model_name, n_classes):
    if model_name == "U-Net":
        return UNet(output_channels=n_classes)
    if model_name == "ResNet34-HR":
        return ResNet34UNet(
            output_channels=n_classes,
            input_size=(192, 1216),
        )
    if model_name == "MiT-B4":
        return MiTB4Seg(
            output_channels=n_classes,
            input_size=(192, 1216),
        )
    raise ValueError(f"Unsupported model in config: {model_name}")


# ------------------------------------------------------------
# Load either individual model or the configured ensemble.
# ------------------------------------------------------------

@st.cache_resource(
    show_spinner="Loading segmentation models...",
    max_entries=1,
)
def load_pipeline(model_mode):
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(
            f"Missing {CONFIG_PATH}. Ensure the artifacts folder is present."
        )

    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    classes = config["classes"]
    postprocess = config["post_processing"]

    model_entries = config["models"]
    selected_model = {
        "ResNet34-HR": "ResNet34-HR",
        "MiT-B4": "MiT-B4",
    }.get(model_mode)
    if selected_model is not None:
        model_entries = [
            entry for entry in model_entries
            if entry["name"] == selected_model
        ]
        if not model_entries:
            raise ValueError(
                f"The config does not include the {selected_model} model."
            )

    loaded_models = []

    for entry in model_entries:
        model_name = entry["name"]
        checkpoint_path = ARTIFACT_DIR / entry["checkpoint"]

        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Missing checkpoint: {checkpoint_path}"
            )

        model = build_model(model_name, len(classes))
        # I load only the project-owned checkpoints committed in this repository.
        state = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )
        model.load_state_dict(state, strict=True)
        model.to(DEVICE)
        model.eval()

        loaded_models.append(
            (model, float(entry["weight"]), model_name)
        )

    return config, classes, postprocess, loaded_models


# ------------------------------------------------------------
# Inference pipeline — same TTA and post-processing as app.py
# ------------------------------------------------------------

def predict_model_tta(model, image_tensor, use_tta=False):
    flips = [(), (3,), (2,), (2, 3)] if use_tta else [()]
    total = 0.0

    with torch.inference_mode():
        for dims in flips:
            x = torch.flip(image_tensor, dims) if dims else image_tensor

            with torch.autocast(
                device_type=DEVICE.type,
                enabled=(DEVICE.type == "cuda"),
            ):
                logits = model(x)

            probabilities = torch.sigmoid(logits.float())
            if dims:
                probabilities = torch.flip(probabilities, dims)

            total = total + probabilities / len(flips)

    return total


def preprocess_image(image):
    pil_image = image.convert("L")
    original_size = pil_image.size
    array = np.asarray(pil_image)

    resized = cv2.resize(
        array,
        (IMAGE_WIDTH, IMAGE_HEIGHT),
        interpolation=cv2.INTER_AREA,
    )

    tensor = torch.from_numpy(
        resized.astype(np.float32) / 255.0
    )[None, None]

    return tensor.to(DEVICE), original_size


def apply_post_processing(probabilities, classes, postprocess):
    outputs = []

    for index, class_name in enumerate(classes):
        params = postprocess[class_name]
        mask = probabilities[:, index] > float(params["thr"])

        keep = (
            mask.flatten(1).sum(1)
            >= int(params["min_area"])
        )

        gate = float(params["gate"])
        if gate > 0:
            keep = keep & (
                probabilities[:, index].flatten(1).amax(1) >= gate
            )

        outputs.append(mask & keep.view(-1, 1, 1))

    return (
        torch.stack(outputs, dim=1)[0]
        .cpu()
        .numpy()
        .astype(np.uint8)
    )


def rle_encode(mask):
    """I encode a binary mask in the competition's column-major RLE format."""
    pixels = np.asarray(mask, dtype=np.uint8).reshape(-1, order="F")
    padded = np.concatenate(([0], pixels, [0]))
    changes = np.flatnonzero(padded[1:] != padded[:-1]) + 1
    changes[1::2] -= changes[::2]
    return " ".join(str(value) for value in changes)


def run_inference(
    image,
    config,
    classes,
    postprocess,
    models,
    use_tta=False,
    overlay_opacity=0.55,
):
    image_tensor, original_size = preprocess_image(image)

    total_weight = sum(weight for _, weight, _ in models)
    probabilities = None

    for model, weight, _ in models:
        model_probabilities = predict_model_tta(model, image_tensor, use_tta)

        if probabilities is None:
            probabilities = model_probabilities * weight
        else:
            probabilities += model_probabilities * weight

    probabilities = probabilities / total_weight

    masks = apply_post_processing(
        probabilities,
        classes,
        postprocess,
    )

    probability_maps = probabilities[0].detach().cpu().numpy()
    gray = image_tensor[0, 0].detach().cpu().numpy()
    base = np.stack([gray, gray, gray], axis=-1)
    base = (base * 255).clip(0, 255).astype(np.uint8)

    overlay = base.copy()
    mask_images = []
    probability_images = []
    report = {}
    rle_strings = {}

    for index, class_name in enumerate(classes):
        mask = masks[index].astype(bool)
        color = np.array(
            PALETTE[index % len(PALETTE)],
            dtype=np.uint8,
        )

        overlay[mask] = (
            (1.0 - overlay_opacity) * overlay[mask].astype(np.float32)
            + overlay_opacity * color.astype(np.float32)
        ).astype(np.uint8)

        area = int(mask.sum())
        rle = rle_encode(mask)
        rle_strings[class_name] = rle
        max_probability = float(probability_maps[index].max())
        report[class_name] = {
            "detected": bool(area > 0),
            "predicted_pixels": area,
            "coverage_percent": round(100.0 * area / mask.size, 4),
            "max_probability": round(max_probability, 4),
            "threshold": float(postprocess[class_name]["thr"]),
            "minimum_area": int(postprocess[class_name]["min_area"]),
            "confidence_gate": float(postprocess[class_name]["gate"]),
            "rle_length": len(rle.split()),
        }

        mask_rgb = np.zeros((*mask.shape, 3), dtype=np.uint8)
        mask_rgb[mask] = color
        mask_pil = Image.fromarray(mask_rgb).resize(
            original_size,
            Image.Resampling.NEAREST,
        )
        mask_images.append((class_name, mask_pil, area))

        probability_map = cv2.resize(
            probability_maps[index],
            original_size,
            interpolation=cv2.INTER_LINEAR,
        )
        heatmap = cv2.applyColorMap(
            (probability_map.clip(0, 1) * 255).astype(np.uint8),
            cv2.COLORMAP_VIRIDIS,
        )
        probability_images.append(
            (class_name, Image.fromarray(cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)))
        )

    overlay_pil = Image.fromarray(overlay).resize(
        original_size,
        Image.Resampling.NEAREST,
    )

    detected = [
        name for name, result in report.items()
        if result["detected"]
    ]

    summary = {
        "selected_pipeline": " + ".join(name for _, _, name in models),
        "models": [
            {"name": name, "weight": weight}
            for _, weight, name in models
        ],
        "detected_classes": detected,
        "class_results": report,
        "input_was_resized_to": f"{IMAGE_WIDTH} × {IMAGE_HEIGHT}",
    }

    return (
        overlay_pil,
        mask_images,
        probability_images,
        masks,
        summary,
        rle_strings,
    )


# ------------------------------------------------------------
# Streamlit user interface
# ------------------------------------------------------------

st.title("🔬 Industrial Surface Defect Segmentation")
st.write(
    "Upload an industrial surface image to view defect predictions, "
    "inspect class-level masks, and download RLE results."
)

if not CONFIG_PATH.exists():
    st.error(f"Model configuration was not found: {CONFIG_PATH}")
    st.stop()

CONFIG = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
CLASSES = CONFIG["classes"]
BASE_POSTPROCESS = CONFIG["post_processing"]

st.sidebar.header("Inference settings")
st.sidebar.caption(f"Compute device: {DEVICE.type.upper()}")
model_mode = st.sidebar.selectbox(
    "Model selection",
    ["ResNet34-HR", "MiT-B4", "Full ensemble"],
    index=0,
    help=(
        "Choose one model for a faster run, or the ensemble for combined "
        "predictions. MiT-B4 and the ensemble may take longer on CPU."
    ),
)
tta_mode = st.sidebar.selectbox(
    "Test-time augmentation",
    ["No flip", "4x flip TTA"],
    index=0,
    help="4x flip TTA runs each selected model four times per image.",
)
use_tta = tta_mode == "4x flip TTA"
overlay_opacity = st.sidebar.slider(
    "Overlay opacity",
    min_value=0.10,
    max_value=0.90,
    value=0.55,
    step=0.05,
)

st.sidebar.header("Post-processing overrides")
st.sidebar.caption("These controls change the displayed prediction and RLE export.")
if st.sidebar.button("Reset to saved settings", use_container_width=True):
    for class_name in CLASSES:
        for setting in ("threshold", "min_area", "gate"):
            st.session_state.pop(f"{setting}_{class_name}", None)
    st.rerun()

POSTPROCESS = {}
for class_name in CLASSES:
    saved = BASE_POSTPROCESS[class_name]
    score = float(saved.get("class_score", 0.0))
    with st.sidebar.expander(f"{class_name} (validation score {score:.4f})"):
        threshold = st.slider(
            "Probability threshold",
            min_value=0.0,
            max_value=1.0,
            value=float(saved["thr"]),
            step=0.01,
            key=f"threshold_{class_name}",
            help="Pixels below this probability are removed.",
        )
        min_area = st.number_input(
            "Minimum mask area (pixels)",
            min_value=0,
            max_value=IMAGE_HEIGHT * IMAGE_WIDTH,
            value=int(saved["min_area"]),
            step=25,
            key=f"min_area_{class_name}",
            help="Masks smaller than this area are removed.",
        )
        gate = st.slider(
            "Image confidence gate",
            min_value=0.0,
            max_value=1.0,
            value=float(saved["gate"]),
            step=0.01,
            key=f"gate_{class_name}",
            help="The class is kept only if its maximum probability reaches this value. Zero disables the gate.",
        )
        POSTPROCESS[class_name] = {
            **saved,
            "thr": float(threshold),
            "min_area": int(min_area),
            "gate": float(gate),
        }

with st.expander("Model information", expanded=False):
    st.write(f"**Selected pipeline:** {model_mode}")
    st.write(f"**Device:** {DEVICE}")
    st.write(f"**Input dimensions:** {IMAGE_WIDTH} × {IMAGE_HEIGHT}")
    st.write("**Classes:** " + ", ".join(CLASSES))
    selected_entries = CONFIG["models"]
    if model_mode != "Full ensemble":
        selected_entries = [
            entry for entry in selected_entries
            if entry["name"] == model_mode
        ]
    st.write("**Model weights:**")
    st.json(
        [
            {"name": entry["name"], "ensemble_weight": entry["weight"]}
            for entry in selected_entries
        ]
    )

uploaded_file = st.file_uploader(
    "Upload a surface image",
    type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
)

if uploaded_file is not None:
    try:
        input_image = Image.open(uploaded_file).convert("RGB")

        left, right = st.columns(2)
        with left:
            st.subheader("Input image")
            st.image(input_image, width="stretch")

        with right:
            st.subheader("Image details")
            st.write(f"Original dimensions: {input_image.width} × {input_image.height}")
            st.write(f"Model input dimensions: {IMAGE_WIDTH} × {IMAGE_HEIGHT}")

        if st.button("Analyze image", type="primary", width="stretch"):
            with st.spinner("Running defect segmentation..."):
                CONFIG, CLASSES, _, MODELS = load_pipeline(model_mode)
                if DEVICE.type == "cuda":
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                started = time.perf_counter()
                (
                    overlay,
                    mask_images,
                    probability_images,
                    binary_masks,
                    summary,
                    rle_strings,
                ) = run_inference(
                    input_image,
                    CONFIG,
                    CLASSES,
                    POSTPROCESS,
                    MODELS,
                    use_tta,
                    overlay_opacity,
                )
                if DEVICE.type == "cuda":
                    torch.cuda.synchronize()
                elapsed = time.perf_counter() - started

            st.success("Analysis completed.")
            st.metric("Inference time", f"{elapsed:.2f} seconds")
            if DEVICE.type == "cuda":
                peak_memory = torch.cuda.max_memory_allocated() / (1024 ** 3)
                st.metric("Peak GPU memory", f"{peak_memory:.2f} GB")

            st.subheader("Prediction overview")
            legend = " &nbsp; ".join(
                f'<span style="color:rgb{PALETTE[index]};">■ {class_name}</span>'
                for index, class_name in enumerate(CLASSES)
            )
            st.markdown(legend, unsafe_allow_html=True)
            input_column, overlay_column = st.columns(2)
            with input_column:
                gray_input = cv2.cvtColor(
                    np.asarray(input_image.convert("RGB")),
                    cv2.COLOR_RGB2GRAY,
                )
                resized_input = cv2.resize(
                    gray_input,
                    (IMAGE_WIDTH, IMAGE_HEIGHT),
                    interpolation=cv2.INTER_AREA,
                )
                st.image(
                    resized_input,
                    caption="Preprocessed grayscale input",
                    width="stretch",
                    clamp=True,
                )
            with overlay_column:
                st.image(
                    overlay,
                    caption="Predicted defect overlay",
                    width="stretch",
                )

            st.subheader("Class-wise prediction details")
            table_rows = []
            for class_name in CLASSES:
                result = summary["class_results"][class_name]
                table_rows.append(
                    {
                        "Defect class": class_name,
                        "Detected": "Yes" if result["detected"] else "No",
                        "Area (px)": result["predicted_pixels"],
                        "Coverage (%)": result["coverage_percent"],
                        "Max probability": result["max_probability"],
                        "Threshold": result["threshold"],
                        "Min area": result["minimum_area"],
                        "Gate": result["confidence_gate"],
                        "RLE length (tokens)": result["rle_length"],
                    }
                )
            st.dataframe(table_rows, hide_index=True, use_container_width=True)

            with st.expander("Per-class masks and probability heatmaps"):
                for index, class_name in enumerate(CLASSES):
                    mask_column, probability_column = st.columns(2)
                    area = int(binary_masks[index].sum())
                    max_probability = summary["class_results"][class_name][
                        "max_probability"
                    ]
                    with mask_column:
                        st.image(
                            mask_images[index][1],
                            caption=f"{class_name} binary mask ({area:,} px)",
                            width="stretch",
                        )
                    with probability_column:
                        st.image(
                            probability_images[index][1],
                            caption=(
                                f"{class_name} probability heatmap "
                                f"(max {max_probability:.3f})"
                            ),
                            width="stretch",
                        )

            st.subheader("Detection summary")
            if summary["detected_classes"]:
                st.warning(
                    "Detected classes: "
                    + ", ".join(summary["detected_classes"])
                )
            else:
                st.success("No defects detected by the selected pipeline.")

            with st.expander("Technical prediction summary"):
                st.json(summary)

            csv_buffer = io.StringIO()
            writer = csv.writer(csv_buffer)
            writer.writerow(["ID", "image_id", "defect_type", "mask_rle"])
            image_id = Path(uploaded_file.name).stem
            for index, class_name in enumerate(CLASSES, start=1):
                writer.writerow(
                    [index, image_id, class_name, rle_strings[class_name]]
                )

            st.download_button(
                "Download RLE predictions (CSV)",
                data=csv_buffer.getvalue(),
                file_name=f"{image_id}_predictions.csv",
                mime="text/csv",
                type="primary",
            )

            overlay_bytes = io.BytesIO()
            overlay.save(overlay_bytes, format="PNG")

            st.download_button(
                "Download prediction overlay",
                data=overlay_bytes.getvalue(),
                file_name="defect_segmentation_overlay.png",
                mime="image/png",
            )

    except Exception as exc:
        st.error(f"Image processing failed: {exc}")

st.divider()
st.caption(
    "The app converts each image to grayscale and resizes it to 800 × 128. "
    "The CSV contains one row per defect class for the uploaded image; "
    "it is not a complete multi-image Kaggle submission."
)
