---
title: Industrial Surface Defect Segmentation
emoji: 🏭
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 5.23.3
app_file: app.py
pinned: false
---

# Industrial Surface Defect Segmentation

Interactive Gradio application for the four-class industrial surface-defect segmentation model from the Kaggle notebook.

## What it does

- Accepts an uploaded surface image.
- Converts it to grayscale and resizes it to the notebook input grid (800 × 128).
- Loads the selected model or weighted ensemble exported from the notebook.
- Uses the notebook's four-way flip test-time augmentation (TTA).
- Applies the validation-tuned threshold, minimum-area and confidence-gate settings.
- Returns an overlay, class-wise masks and a JSON detection summary.

## Required model artifacts

Create an `artifacts/` directory and upload the following files from the Kaggle notebook export:

- `artifacts/config.json`
- One `.pth` state-dict file for every model in the selected pipeline.

The app intentionally does not contain model weights. They must be exported from the trained Kaggle session; training is not performed on Hugging Face Spaces.

## Deploy

1. Create a new **Gradio** Space on Hugging Face.
2. Upload `app.py`, `requirements.txt`, `README.md`, and the complete `artifacts/` directory.
3. Choose a GPU hardware option if available. MiT-B4 at 192 × 1216 with four-way TTA is computationally expensive on CPU.
4. Wait for the Space to build, then upload a grayscale surface image and click **Analyze image**.

## Notes

- The app expects the exported checkpoints to be raw `model.state_dict()` files.
- The checkpoint architecture must match the notebook's `UNet`, `ResNet34UNet`, or `MiTB4Seg` implementation.
- The Hugging Face Transformers version is pinned because the MiT-B4 checkpoint uses the Hugging Face SegFormer implementation.
- For private or sensitive industrial images, use a private Space and review the platform's data-handling settings.
