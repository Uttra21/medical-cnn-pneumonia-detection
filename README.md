# Pneumonia Detection from Chest X-rays

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Uttra21/medical-cnn-pneumonia-detection/blob/main/Pneumonia_Detection_CNN.ipynb)
[![Live demo](https://img.shields.io/badge/Live%20demo-runs%20in%20your%20browser-0f6fb3)](https://uttra21.github.io/medical-cnn-pneumonia-detection/)

A PyTorch project that classifies paediatric chest X-rays as **NORMAL** or **PNEUMONIA**. It compares a custom CNN trained from scratch with ImageNet-pretrained ResNet-18 (frozen and fine-tuned), evaluates on patients the models have never seen, and explains predictions with Grad-CAM. A [live demo](https://uttra21.github.io/medical-cnn-pneumonia-detection/) runs the fine-tuned model and its heatmap entirely in the browser.

> **Educational project — not a medical device.** The models were trained and tested on one public dataset from a single hospital and must not be used for diagnosis or clinical decisions.

## Contents

```
Pneumonia_Detection_CNN.ipynb    training, evaluation, Grad-CAM, export and publishing (Colab-ready)
src/model.py                     model definitions, preprocessing and Grad-CAM helpers
predict.py                       command-line inference with optional heatmap output
docs/                            browser demo (ONNX Runtime Web), served by GitHub Pages
deploy/export_onnx.py            converts the checkpoint for the browser demo
deploy/update_readme_results.py  fills the results tables below from results/
models/                          trained checkpoint (pneumonia_resnet18.pth)
results/                         figures and metric tables produced by the notebook
```

## Dataset

[Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) on Kaggle, from Kermany, D.S. et al. (2018), *"Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning"*, **Cell** 172(5), 1122–1131. The images are anterior-posterior chest X-rays of children aged 1–5 from Guangzhou Women and Children's Medical Center.

| Split | NORMAL | PNEUMONIA |
|---|---:|---:|
| Official train + val (pooled) | 1,349 | 3,883 |
| Official test (held out) | 234 | 390 |

### Patient-level validation split

Many children have several X-rays (`person123_bacteria_456.jpeg` and `person123_virus_789.jpeg` are the same patient). A random image-level split puts the same patient in both training and validation, which makes validation scores look much better than performance on new patients. Here the pooled training data is split with `StratifiedGroupKFold` by patient ID (about 83% / 17%), with no patient in both sets. The official test set, which contains different patients, is used only for final evaluation.

![Dataset samples](results/dataset_samples.png)

## Method

- **Preprocessing:** grayscale, resized to 256×256 once and cached, then 224×224 input with ImageNet normalisation.
- **Augmentation:** random resized crop (80–100%), rotation ±10°, brightness and contrast jitter. Horizontal flips are not used because they mirror the anatomy.
- **Class imbalance:** the training set is about 74% pneumonia, so cross-entropy is weighted by inverse class frequency. An unweighted fine-tuned model is included as an ablation.
- **Models:**

| Setup | Description |
|---|---|
| `custom_cnn` | 4 conv blocks (32→256 channels), global average pooling, dropout 0.4; 389,890 parameters; 12 epochs |
| `resnet18_frozen` | ResNet-18 (ImageNet), backbone frozen including BatchNorm statistics; only the final layer trained; 5 epochs |
| `resnet18_finetuned` | continues from `resnet18_frozen` with all layers trained (backbone lr 3e-5, head 3e-4); 6 epochs |
| `resnet18_finetuned_unweighted` | same as above with unweighted loss (ablation) |

- **Training:** AdamW with cosine decay, mixed precision on GPU, best epoch chosen by validation loss. Each setup is trained with three seeds.
- **Decision threshold:** chosen on the patient-level validation set as the highest threshold that keeps sensitivity at or above 95%. Results are reported at that threshold and at the default 0.5.

## Results

<!-- RESULTS:START -->
Official test set: 624 X-rays (234 NORMAL, 390 PNEUMONIA). Mean ± std over 3 seeds. Percentages except the last two columns, which count test images.

**Threshold tuned on the patient-level validation set** (sensitivity ≥ 95%):

| Setup | Threshold | Accuracy | Sensitivity | Specificity | F1 | ROC-AUC | Missed pneumonia | False alarms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `custom_cnn` | 0.62 | 89.0 ± 1.6 | 97.0 ± 1.3 | 75.6 ± 3.2 | 91.7 ± 1.2 | 94.7 ± 1.2 | 12 ± 5 | 57 ± 8 |
| `resnet18_frozen` | 0.34 | 85.5 ± 1.1 | 98.5 ± 0.0 | 64.0 ± 3.0 | 89.5 ± 0.7 | 95.0 ± 0.3 | 6 ± 0 | 84 ± 7 |
| `resnet18_finetuned` | 0.66 | 92.6 ± 0.3 | 98.0 ± 1.0 | 83.6 ± 2.5 | 94.3 ± 0.2 | 97.9 ± 0.0 | 8 ± 4 | 38 ± 6 |
| `resnet18_finetuned_unweighted` | 0.78 | 92.1 ± 1.1 | 98.1 ± 0.5 | 82.2 ± 3.6 | 94.0 ± 0.7 | 97.8 ± 0.1 | 7 ± 2 | 42 ± 8 |

**Default threshold 0.5:**

| Setup | Threshold | Accuracy | Sensitivity | Specificity | F1 | ROC-AUC | Missed pneumonia | False alarms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `custom_cnn` | 0.50 | 87.7 ± 2.2 | 98.3 ± 0.5 | 69.9 ± 6.2 | 90.9 ± 1.5 | 94.7 ± 1.2 | 7 ± 2 | 70 ± 15 |
| `resnet18_frozen` | 0.50 | 88.1 ± 1.1 | 96.1 ± 0.8 | 74.9 ± 3.7 | 91.0 ± 0.7 | 95.0 ± 0.3 | 15 ± 3 | 59 ± 9 |
| `resnet18_finetuned` | 0.50 | 92.3 ± 0.6 | 98.8 ± 0.4 | 81.5 ± 2.0 | 94.1 ± 0.5 | 97.9 ± 0.0 | 5 ± 2 | 43 ± 5 |
| `resnet18_finetuned_unweighted` | 0.50 | 90.3 ± 0.8 | 99.1 ± 0.1 | 75.5 ± 2.4 | 92.7 ± 0.6 | 97.8 ± 0.1 | 3 ± 1 | 57 ± 6 |
<!-- RESULTS:END -->

![ROC curves](results/roc_curves.png)

![Confusion matrices](results/confusion_matrices.png)

Training curves: [results/training_curves.png](results/training_curves.png). Per-run metrics: [results/metrics_all_runs.csv](results/metrics_all_runs.csv).

## Explainability (Grad-CAM)

ResNet-18 ends in global average pooling followed by a single linear layer. For this architecture the class activation map (final-layer weights applied to the last convolutional feature maps) is equivalent to Grad-CAM on that layer and needs no backward pass. The notebook, `predict.py` and the browser demo all use this computation. The grid below shows correct predictions alongside the model's errors.

![Grad-CAM grid](results/gradcam_grid.png)

## Usage

### Train

Open the notebook with the Colab badge, select a T4 GPU runtime, add a Kaggle API token as a Colab secret named `KAGGLE_API_TOKEN`, and run all cells. With three seeds a run takes roughly 30–40 minutes. Section 13 pushes the trained model, results and browser demo to this repository (needs a `GITHUB_TOKEN` secret with Contents read/write access).

### Predict from the command line

```bash
pip install -r requirements.txt
python predict.py path/to/xray.jpeg
python predict.py path/to/folder/ --json
python predict.py xray.jpeg --cam heatmap.png       # save a Grad-CAM overlay
python predict.py xray.jpeg --threshold 0.7         # override the stored threshold
```

## Deployment (GitHub Pages, free)

The demo in `docs/` is a static page. The fine-tuned ResNet-18 is exported to ONNX with two outputs, the class logits and the 7×7 activation map, and runs in the visitor's browser with [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/). The page reproduces the training preprocessing (including Pillow's resize) so browser scores match `predict.py`. Images never leave the visitor's device.

To update the demo after retraining:

```bash
pip install onnx onnxscript onnxruntime
python deploy/export_onnx.py      # writes docs/model.onnx and docs/model.json and checks them against PyTorch
git add docs && git commit -m "Update demo model" && git push
```

GitHub Pages is enabled under **Settings → Pages → Deploy from a branch → `main` / `docs`**.

## Limitations

- **Single source.** All images come from one paediatric centre; performance on adult X-rays, other hospitals, scanners or acquisition protocols has not been measured.
- **Dataset shift between splits.** The official test set behaves differently from the training data, which is why accuracy on new patients is lower than on validation. Shortcut features such as text markers, borders or exposure differences may contribute to predictions.
- **Image-level labels only.** The labels say whether pneumonia is present, not where; Grad-CAM maps are coarse (7×7) and show what the model used, not confirmed pathology.
- **Binary task.** Bacterial and viral pneumonia are merged, and other conditions are not represented.

## Future work

- External validation on a different dataset (e.g. RSNA Pneumonia Detection, NIH ChestX-ray14).
- Calibration analysis and temperature scaling.
- Lung-field segmentation or cropping to reduce shortcut learning.
- Additional architectures (DenseNet-121, EfficientNet-B0).

## Disclaimer

Developed for academic and educational purposes. This is not a certified medical diagnostic system and must not be used for clinical decision-making.
