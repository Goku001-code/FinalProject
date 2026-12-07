# Deepfake Face Detection with a Pre-trained Hugging Face Vision Transformer

Final project for *Data Science & AI: Applied AI with Hugging Face*.

**Authors:** [add your name(s) here]

## Project question

1. Can a published, pre-trained detector separate fake faces from real ones?
2. *(Optional extra)* Does fine-tuning only its final classifier reduce false alarms while still catching fakes?

## Dataset

- **Name:** [`JamieWithofs/Deepfake-and-real-images-validation`](https://huggingface.co/datasets/JamieWithofs/Deepfake-and-real-images-validation) on Hugging Face (split: `validation`).
- **Size:** 2,041 images (1,081 Real, 960 Fake). Every image is a 600 x 600 JPEG with a label (0 = Fake, 1 = Real).
- **Source and licence:** the dataset page has no description, so the original photo sources, the methods used to create the fakes and the licence are unknown. We link to the dataset instead of redistributing it.
- **Why it suits the project:** it has labelled real and fake faces in similar numbers, is clean and uniform, and is small enough to run on free Colab. See Section 1.1 of the notebook.
- **Cleaning:** images are decoded once, rotated by EXIF orientation and converted to RGB; unreadable files are skipped; identical files are removed and files with conflicting labels are dropped.

## Model

- **Name:** [`shivani1511/deepfake-image-detector-new-latest-v2`](https://huggingface.co/shivani1511/deepfake-image-detector-new-latest-v2), a Vision Transformer (about 85.8M parameters) fine-tuned for real-vs-fake faces.
- **Download:** automatic. The notebook downloads the model from Hugging Face at a pinned revision. No account or API key is needed.
- **Pinned versions (for reproducibility):**
  - Dataset revision: `015ab594897a48777a5d26f811851dee35f29151`
  - Model revision: `ff8f5d932bcb3b7268f044db80347ca6b584da41`
  - Random seed: 42

## Repository structure

```
.
├── README.md
├── requirements.txt
├── presentation.pdf          # project report (PDF)
├── notebook/
│   └── DeepFake_improved.ipynb
└── results/
    ├── figures/              # charts created by the notebook (.png)
    ├── evaluation.csv        # before/after comparison (copy of before_after.csv)
    └── ...                   # metrics.json, summary.txt, predictions.csv, etc.
```

## How to run

### Option A: Google Colab (recommended)

1. Go to <https://colab.research.google.com>, choose **File > Upload notebook** and select `notebook/DeepFake_improved.ipynb`. (You can also open it from the **GitHub** tab by pasting this repository's URL.)
2. Optional: choose **Runtime > Change runtime type > GPU**. It is faster but not required.
3. Choose **Runtime > Run all**. Colab already has the required libraries.
4. The dataset and model download automatically.
5. The last cell saves the results to `face_project_results.zip` and downloads it.

### Option B: your own computer

```bash
git clone <this-repository-url>
cd <repository-folder>
pip install -r requirements.txt
jupyter notebook notebook/DeepFake_improved.ipynb
```

Then run all cells. An internet connection is needed to download the dataset and the model.

## What the notebook does

1. Loads and cleans the dataset (Section 1) and explains why it suits the project (Section 1.1).
2. Explores the data with statistics and charts (Section 2).
3. Preprocesses the images with the model's own image processor and creates the data split (Section 3).
4. Loads the model and rebuilds its custom classifier head from the published checkpoint (Section 4).
5. Finds which model output means Fake and which means Real using 100 reserved images (Section 5).
6. Evaluates the published model on 1,941 other images and examines its mistakes (Section 6).
7. Fine-tunes only the final classifier and compares it with the original on 292 test images (Section 7).
8. Presents findings, limitations and the conclusion (Section 8), then a demo and export (Section 10).

## Main results

**Published model, used as released (1,941 images, no training by us)**

| Metric | Result |
|---|---|
| Accuracy | **96.3%** (95% CI 95.4-97.1%) |
| Majority-class baseline | 53.1% |
| Balanced accuracy | 96.3% |
| ROC-AUC | 0.991 |
| Fake precision / recall | 0.96 / 0.96 |
| Real precision / recall | 0.97 / 0.96 |
| False alarms (real flagged fake) | 37 |
| Missed fakes | 34 |

Mean confidence was 95.9% when the model was right and 76.2% when it was wrong, but some mistakes were made with 97-100% confidence.

**Fine-tuning experiment (backbone frozen, final classifier trained for 3 epochs, 292 test images)**

| Metric | Original | Fine-tuned |
|---|---|---|
| Accuracy | 96.23% | 96.58% |
| Fake recall | 94.89% | 95.62% |
| False alarms | 4 | 4 |
| Missed fakes | 7 | 6 |

Fine-tuning fixed one image and broke none (exact McNemar p = 1.000), so the evidence is insufficient to say it helps. The two result tables use different image sets and should not be compared with each other.

## Limitations

- One dataset and one random split; the 292-image test set is small.
- The dataset's origin is undocumented. The model card says the detector was fine-tuned on a "Real and Fake Faces" collection, so some of our images may have been part of its training data. We could not verify this, so the 96.3% may be optimistic.
- Only identical files were checked for duplicates, not near-duplicates or photos of the same person.
- Only the final classifier was trained, for three epochs; validation loss was still falling.
- Robustness to newer image generators, heavily edited or compressed images is unknown.
- Confidence scores can mislead. A detector's output is evidence, not proof.

## Technical difficulties

- The checkpoint stores its classifier under different tensor names from the standard `ViTForImageClassification`, so a plain load leaves the classifier randomly initialised. The notebook rebuilds it from the stored weights and checks that every tensor matches.
- The model's config does not name its outputs Fake/Real, so the notebook identifies the output order using 100 reserved images.

## Files created by the notebook (`results/`)

| File | Content |
|---|---|
| `*.png` | Charts: class counts, samples, distributions, confusion matrix, ROC curve, confidence, mistakes, training loss, before/after |
| `metrics.json`, `summary.txt` | Metrics of the published model with model and dataset versions |
| `predictions.csv` | Prediction for each evaluated image |
| `calibration.csv` | Predictions on the 100 label-check images |
| `before_after.csv` | Original vs fine-tuned comparison (also saved as `evaluation.csv`) |
| `test_predictions.csv` | Both classifiers' predictions on the 292 test images |
| `image_splits.csv` | Which split each image belongs to |
| `training_history.csv` | Training and validation loss per epoch |
| `classifier_head.pt` | The fine-tuned final classifier (small file; the frozen backbone is not saved) |

## Notes

- The repository contains no API keys, passwords or private data. The dataset is not included; the notebook downloads it from Hugging Face.
- This project is for learning. A detector's result should not be used alone to accuse anyone of using a fake image.
