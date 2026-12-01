# Explainable AI for Pneumonia Detection on Chest X-rays

Binary classification of paediatric chest X-rays (**PNEUMONIA = 1, NORMAL = 0**) with three models,
followed by two XAI methods — **Grad-CAM** and **LIME** — to check whether the model's reasoning is
reasonable enough for hospital use.

Explainable AI course, Assignment 3 — Mohaned Altater, Universiti Malaya.

## Run it

1. Open `Assignment3_XAI_Pneumonia.ipynb` in [Google Colab](https://colab.research.google.com/).
2. Set **Runtime → Change runtime type → T4 GPU**.
3. **Runtime → Run all** (≈ 45 min). The dataset
   ([Kaggle: chest-xray-pneumonia](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia))
   is downloaded automatically with `kagglehub`; figures and `results.json` are written to `/content/outputs`.

Environment used: Python 3.13, TensorFlow 2.21 / Keras 3.13, scikit-learn 1.6, LIME 0.2.0.1, Tesla T4. Seed = 42.

| Path | Content |
|---|---|
| `Assignment3_XAI_Pneumonia.ipynb` | Full pipeline with saved outputs |
| `figures/` | All figures produced by the notebook |
| `results/results.json` | Every number quoted below |
| `results/test_predictions.csv` | Per-image test predictions and Grad-CAM statistics |

## Method

- **Data:** 5,856 images → 5,824 after removing 32 exact duplicates (MD5). The official `val` folder has only
  16 images, so `train` + `val` were re-split 85/15 **grouped by patient ID** (no patient in both sets).
  The official `test` folder (618 images) was used once, at the end.
- **Pre-processing:** 224×224 RGB; VGG16 `preprocess_input` / [0,1] scaling / StandardScaler + PCA, each fitted on
  training data only; light augmentation on training images only (no horizontal flip); balanced class weights.
- **Models:** M1 VGG16 (ImageNet, fine-tuned block 5) · M2 small CNN from scratch · M3 PCA(150) + Logistic Regression.
- **Decision threshold:** chosen to maximise F1 on the validation set, then fixed for the test set.
- **XAI:** Grad-CAM on `block5_conv3` and LIME (SLIC ≈ 50 superpixels, 1,000 samples), both explaining the
  PNEUMONIA score of the same VGG16 model on the same four test cases (TN, TP, FP, FN). Extra checks: mean Grad-CAM
  over the whole test set, LIME seed stability, Grad-CAM vs LIME rank correlation, and a deletion (faithfulness) test.

## Findings

### 1. Model comparison (test set, n = 618, positive class = PNEUMONIA)

| Model | Threshold (val) | Val F1 | **Test F1** | Precision | Recall | Specificity | AUC |
|---|---|---|---|---|---|---|---|
| M1 VGG16 transfer | 0.07 | 0.987 | **0.833** | 0.715 | 0.997 | 0.333 | **0.964** |
| M2 Small CNN | 0.27 | 0.947 | 0.823 | 0.707 | 0.984 | 0.316 | 0.902 |
| M3 PCA + LogReg | 0.28 | 0.975 | 0.826 | 0.711 | 0.984 | 0.329 | 0.883 |

At the default 0.5 threshold, the test F1 scores are 0.880 / 0.841 / 0.836, and VGG16 specificity rises to 0.55.

- VGG16 is best on every measure and was used for the XAI analysis.
- **All models lose about 0.15 F1 between validation and test.** Almost every error is a NORMAL image called
  PNEUMONIA (VGG16: 154 false positives vs 1 false negative). The test folder differs from the training
  distribution, and a threshold tuned on in-distribution validation data does not transfer.

![Model comparison](figures/fig_model_comparison.png)

### 2. Grad-CAM: where the model looks

![Grad-CAM cases](figures/fig3_gradcam_cases.png)

- For correctly detected pneumonia, the mean heat-map concentrates on the **lower lung zones** (both bases), where
  consolidation and opacity are typical. This is clinically plausible evidence.
- The model also uses **non-anatomical cues**. Heat often sits on the image border, shoulders and the
  **"R" laterality marker**: 28% of test images have more than half their Grad-CAM energy in the outer 10% border band.
- The confidently wrong false positive (C3, P = 1.00) is a low-contrast, hazy exposure with a large "R" marker.
  The model reads the diffuse haze as pneumonia.

![Mean Grad-CAM](figures/fig_gradcam_mean.png)

### 3. LIME: a model-agnostic second opinion

![LIME cases](figures/fig4_lime_cases.png)

- LIME agrees with Grad-CAM on correct cases (Spearman ρ = 0.47–0.58 per case) but hardly at all on the false positive (ρ = 0.15).
- LIME makes the shortcut more explicit. In C2 and C3 the superpixels that most support PNEUMONIA are **outside the
  lungs** (body edge, background strip, "R" marker). In C1, clear aerated lung **opposes** PNEUMONIA, which is sensible.
- LIME is reasonably stable across seeds (weight ρ = 0.82–0.96) but its top-5 regions change (Jaccard 0.46–0.67).
  It is also about 30× slower (24 s vs 0.8 s per image).
- **Deletion test** (30 images, blur the top ~20%): P(pneumonia) drops by 0.071 on average for Grad-CAM regions,
  0.026 for LIME and −0.036 for random regions. Both methods point to regions that matter more than chance, but the median drop
  is ≈ 0: the model is so saturated that a single region rarely changes its decision.

### 4. Can the hospital deploy it?

**Not yet.** Recall is excellent (1 missed pneumonia in 387), and the model often relies on plausible lower-zone
opacities. But both XAI methods show it also relies on markers, borders and exposure. That is consistent with its
poor specificity on the shifted test set. Before deployment it would need:

- external validation on data from other hospitals
- recalibrating the threshold on representative data
- cropping or masking to the lung fields, or lung segmentation
- a radiologist's review of the highlighted regions

## References

- Kermany, D. S. et al. (2018). Identifying medical diagnoses and treatable diseases by image-based deep learning. *Cell*, 172(5), 1122–1131.
- Simonyan, K., & Zisserman, A. (2015). Very deep convolutional networks for large-scale image recognition. *ICLR*.
- Selvaraju, R. R. et al. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. *ICCV*.
- Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). "Why should I trust you?" Explaining the predictions of any classifier. *KDD*.
- Zech, J. R. et al. (2018). Variable generalization performance of a deep learning model to detect pneumonia in chest radiographs. *PLoS Medicine*, 15(11).
