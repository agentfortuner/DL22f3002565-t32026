# Milestone 4 Report — Training Optimization and Validation

**Milestone date:** 12 November 2026
**Project:** Industrial Surface Defect Segmentation (SurfaceGuard AI)

## 1. Purpose

In this milestone, I examined class and pixel imbalance, sampling, learning-rate schedules, early stopping, mixed precision, validation behavior, and controlled training changes. I also trained a small U-Net baseline and compared it with several six-epoch variations.

## 2. Dataset and training setup

I selected the first **1,200 alphabetically sorted image IDs** from the competition training data and retained all four category rows for each image, giving **4,800 image–category pairs**. I decoded RLE masks on the native **128 × 800** canvas. I split the images into **960 training** and **240 validation** images, keeping each image's four masks together. The U-Net had **7,763,140 parameters**. The notebook used a six-epoch training plan, GPU when available, automatic mixed precision when CUDA was available, and Weights & Biases logging.

## 3. Imbalance and training-design findings

- The selected subset contained **578 clean images**. The numbers of images containing defects `a`, `b`, `c`, and `d` were **107, 35, 438, and 181**. The unmerged labels formed 15 clean/defect-combination groups, with group sizes ranging from 1 to 578.
- `defect_b` occupied only **0.0160%** of the selected pixel canvas. Its mean mask area among positive images was **561.5 pixels**, with about **6,251 negative pixels per positive pixel**. This shows why pixel-level imbalance is severe even when an image-level sampler is used.
- Bounded square-root sampling changed the expected clean-image share from **48.17%** to **28.81%** and increased expected `defect_b` draws from **35** to about **104.69** per 1,200 draws (**2.99×**). Ten groups reached the weight cap.
- The early-stopping example stopped at epoch 10 and restored epoch 7 with score **0.671** under the specified `min_delta`; with zero `min_delta`, it continued to epoch 11.
- The memory example estimated **400 MB** for parameter, gradient, and AdamW state, and **2,800 MB** versus **1,600 MB** at batch size 16 for FP32 versus AMP activations. Gradient accumulation of four micro-batches produced an effective batch of 32 in the example.
- The selected subset had **4,039 empty image–category pairs** out of 4,800. An all-empty prediction therefore scored **0.8415 naive mean Dice** but only **0.3000** under the weighted competition metric. This is why naive Dice can be misleading for this dataset.

## 4. Baseline and controlled experiments

The baseline split contained 960 training and 240 validation images. Across the six-epoch warmup/cosine run, training loss decreased, but foreground Dice also collapsed toward zero. Its best reported validation score was **0.28396 at epoch 6**, below the all-empty score of 0.3000. At that epoch, foreground Dice was **0.00013**, empty accuracy was **0.8391**, and the empty-pair false-alarm rate was about **16.09%**.

| Run | Change | Best reported validation score | Epoch | Foreground Dice at selected/best epoch | Observation |
|---|---|---:|---:|---:|---|
| R1 warmup/cosine | Scheduler experiment | 0.28396 | 6 | 0.00013 | Lower than the all-empty baseline |
| R0 constant/natural | Constant learning rate, natural sampling | 0.30000 | 6 | 0.00000 | Reached the all-empty prediction behavior |
| R0b seed 7 | Different seed | 0.29789 | 6 | 0.00000 | No foreground overlap at the selected epoch |
| R2 bounded sampler | Rare-combination sampling | 0.29928 | 6 | 0.00003 | Close to, but below, the all-empty baseline |

The controlled comparison estimated a **0.002** noise band. R1's score change relative to R0 was about **−0.016**, and R2's was about **−0.001**; neither change exceeded the noise band in the positive direction. The sampling strategy changed exposure to rare combinations but did not produce measurable validation improvement in this run.

## 5. Interpretation and limitations

The validation outputs show a key failure mode: losses declined while the model increasingly favored empty masks. The competition score gave credit for correctly empty pairs, so this behavior could look acceptable by a naive aggregate metric even though foreground segmentation was almost absent. The selected 1,200 IDs were alphabetically chosen rather than randomly sampled from the full dataset, which may make the subset unrepresentative. The Q9 size-bin exercise also showed that missing small components affects pair recall differently from the number of missed pixels.

## 6. Conclusion and next steps

This milestone helped me connect imbalance strategies and training controls to measurable validation outcomes. However, the experiments did **not** improve over the all-empty baseline and do not demonstrate a useful segmentation model yet. I should verify threshold and metric implementation, inspect predictions and defect-wise Dice, stratify a broader image-level sample, and adjust the training objective or sampling only after confirming that the model predicts foreground. Checkpoint selection must use the official validation score together with foreground Dice and empty-pair metrics, rather than loss alone.
