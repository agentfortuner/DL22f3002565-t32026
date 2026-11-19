# Milestone 5 Report — Final Inference and Submission

**Milestone date:** 19 November 2026
**Project:** Industrial Surface Defect Segmentation (SurfaceGuard AI)

## 1. Purpose

In this milestone, I worked through threshold selection, connected-component filtering, flip test-time augmentation (TTA), ensembling, inference memory and time estimates, RLE encoding, and final submission checks. The notebook includes both form calculations and reusable code intended to run after trained checkpoints are loaded.

## 2. Answers and analytical findings

| Question | Result |
|---|---|
| Q1 — Probability/logit thresholds | Logit threshold for probability 0.3: **−0.8473**; count at probability 0.5: **2** with `>` and **3** with `>=`; Dice at thresholds 0.3 and 0.5: **0.8571**, **0.4000** |
| Q2 — Threshold sweep | Scores X/Y/Z: **0.6730 / 0.6908 / 0.6120**; best configuration **Y**; false-positive score and empty-prediction accuracy explain the trade-off |
| Q3 — Connected components | **4** components with 8-connectivity, **6** with 4-connectivity; area cutoffs retain **11** pixels at minimum area 5 and **6** pixels at minimum area 6 |
| Q4 — Filtering example | After filtering: foreground Dice **0.5775**, false-positive score **0.9976**, empty accuracy **0.8750**; official score changes from **0.6820** to **0.6913** |
| Q5 — Dataset component removal | With 8-connectivity and a 100-pixel minimum, **48** positive pairs were fully wiped; `defect_c` had the most (**24**) |
| Q6 — Flip TTA | Three views are averaged; two flipped maps are inverse-transformed first. The example gives **0.6667** at the requested pixel and **2** versus **1** positive pixels for correct versus incorrect restoration |
| Q7 — Ensemble example | Soft-vote Dice **1.0000**; hard-vote Dice **0.6667**; weighted probability **0.6600**; probability average **0.3892** versus logit average **0.2689**; the example selects probability averaging |
| Q8 — Memory/time estimate | One full float32 map set: **8.192 GB**; Config A (3 models × 3 views): **73.728 GB** if all maps are retained; Config B (2 × 2): **32.768 GB**. Neither fits 16 GB in that storage pattern. Estimated model-pass time is **9 minutes** for A and **4 minutes** for B; with 8 minutes of I/O/RLE, totals are **17** and **12 minutes**. With the remaining 22-minute compute budget, the form's throughput allows at most **7 three-view models** or **11 two-view models**. |
| Q9 — All-empty baseline | On the full training annotation table, naive mean Dice is **0.8420**, while the official weighted score is **0.3000** |

## 3. Inference workflow in the notebook

I defined helpers to average the original, horizontal-flip, and vertical-flip predictions; restore flipped maps to the original image coordinates; average model probabilities with optional weights; apply per-class thresholds; remove connected components below a per-class area; and encode masks as one-based, column-major RLE. The submission helper uses the sample submission as a template and checks its columns, row count, IDs, image–category pairs, RLE pairs, and image bounds before saving.

I recommend keeping probability accumulation incremental rather than retaining every test-image map for every model and TTA view. Thresholds and minimum component areas should be selected on validation or out-of-fold predictions, with foreground Dice, false-positive behavior, and empty-pair accuracy considered separately.

## 4. Result interpretation and limitations

The calculation examples show why the competition metric matters: an all-empty predictor can receive a high naive mean Dice on an empty-heavy dataset while scoring only 0.3000 officially. Component filtering can improve the toy official score, but it can also erase small real defects. TTA maps must be inverse-transformed before averaging, and probability averaging avoids the different calibration behavior illustrated by logit averaging.

The notebook provides reusable inference and submission functions, but it does **not** construct or load trained checkpoints by itself. The final submission function must be called with the actual trained model instances, the competition sample file, selected class thresholds, and minimum areas. Therefore, the notebook's calculations and estimated run times are not evidence of a submitted Kaggle score. The 17-minute and 12-minute estimates depend on the form's assumed 12 ms per forward pass and will vary with the Kaggle GPU and I/O speed.

## 5. Conclusion and next steps

This milestone organizes a safe final-inference path from model probabilities to thresholded masks, post-processing, RLE, and CSV validation. Before submission, I should load the chosen checkpoints, check output shape and preprocessing against training, validate thresholds without tuning on leaderboard feedback, run a timed small batch, and compare the finished CSV to `sample_submission.csv`. Only after a complete inference run should I record a leaderboard score.
