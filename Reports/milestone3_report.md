# Milestone 3 Report — Transfer Learning and Stronger Segmentation Models

**Milestone date:** 5 November 2026
**Project:** Industrial Surface Defect Segmentation (SurfaceGuard AI)

## 1. Purpose

In this milestone, I compared encoder–decoder segmentation models and studied how transfer learning, grayscale inputs, loss functions, and model capacity affect defect segmentation. I used four independent output channels because each image can contain masks for multiple defect categories.

## 2. Dataset and experimental setup

I used the competition's `public/train.csv` and training images. The notebook grouped the four defect annotations by image and split images into **9,114 training** and **2,279 validation** examples from **11,393 images**, keeping all categories for an image together. Images were read as grayscale at **128 × 800** pixels. I decoded the one-based, column-major RLE masks into four aligned binary channels.

I trained a U-Net with a ResNet-34 encoder from random initialization and the same architecture with ImageNet encoder weights. Both used AdamW (learning rate `3e-4`, weight decay `1e-2`), batch size 16, five epochs, and a 50/50 BCE-plus-Dice loss. I also ran an ImageNet-initialized EfficientNet-B0 U-Net for the model-size comparison. The validation threshold was fixed at 0.5.

## 3. Foundations and design findings

- Four stride-2 reductions map a 128 × 800 input to an **8 × 50** bottleneck. With width 799, the decoder/skip mismatch is one pixel and needs a shape correction before concatenation.
- The ResNet-34 and EfficientNet-B0 U-Nets had **24,430,532** and **6,251,328** parameters. EfficientNet-B0 used **74.4% fewer**; freezing the ResNet-34 encoder leaves **12.9%** trainable.
- Summing the three RGB first-layer kernels preserves the response for a copied grayscale image, while one input channel transfers one-third as much image data. A 3 × 3 kernel with dilation 6 or 12 has an effective field of **13 × 13** or **25 × 25**, allowing multi-scale context without additional pooling.
- The toy Soft Dice losses were **0.9851** for a uniform low-probability map and **0.0524** for a foreground-focused map. A clean empty-mask prediction had Dice loss **0.0000** versus **0.4879** after a false positive. Because softmax permits only one class per pixel, independent sigmoid channels are suitable when masks may overlap.

## 4. Validation results

The table reports the best validation score proxy observed during each five-epoch run and the epoch-5 result. The proxy is calculated in the notebook from its validation components; it is **not a Kaggle leaderboard score**.

| Model | Parameters | Best observed proxy | Epoch | Epoch-5 proxy | Epoch-5 foreground Dice |
|---|---:|---:|---:|---:|---:|
| Random-init ResNet-34 U-Net | 24,430,532 | 0.4793 | 2 | 0.3008 | 0.0011 |
| ImageNet ResNet-34 U-Net | 24,430,532 | 0.5641 | 1 | 0.3253 | 0.0364 |
| ImageNet EfficientNet-B0 U-Net | 6,251,328 | 0.6415 | 2 | 0.4747 | 0.2521 |

The best checkpoint was not always the final epoch; for example, EfficientNet-B0 peaked at epoch 2. At epoch 5, it led both ResNet-34 variants, but its foreground Dice was still only **0.2521**.

## 5. Interpretation and limitations

The results support testing pretrained encoders and compact models, but they do not establish a reliable winning architecture. Validation Dice and the score proxy changed sharply between epochs, and the fixed 0.5 threshold left the final ResNet runs with almost no foreground overlap. A falling loss alone did not mean that defect masks improved. I ran a single image-level split for five epochs, so the comparison is sensitive to that split and threshold.

## 6. Conclusion and next steps

I learned that transfer learning and parameter count are useful model choices, while threshold selection, class imbalance, and checkpoint selection strongly affect the final mask. In the next milestone, I should select checkpoints using the official validation score, inspect per-class and empty-pair behavior, tune thresholds on validation predictions, and confirm results with another split or out-of-fold predictions before drawing a final model conclusion.
