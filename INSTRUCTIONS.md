# How to Run the Group 9 Project

**Course:** CSC 407 – AI Essentials
**Topic:** Machine Learning for Crop Yield Prediction and Agricultural Planning
**Dataset:** PlantVillage (leaf images, 38 classes, about 54,000 images)
**Models compared:** Custom CNN (baseline), MobileNetV3, ResNet50
**Metrics:** Accuracy, Macro-F1, Precision, Recall, Confusion Matrix, ROC-AUC

---

The results of our full run are in [RESULTS.md](RESULTS.md), with all charts in the `results` folder.

## What you need

You should have received two files. Keep them in the same folder:

| File | What it is |
|---|---|
| `group9_plantvillage.py` | The full project: downloads data, trains all three models, evaluates and compares them |
| `requirements.txt` | The Python libraries the script needs |

You also need:

- **Python 3.9 or newer**
- **Git** (the script uses it to download the dataset)
- **About 6 GB of free disk space**
- **A GPU (strongly recommended).** The full run takes roughly 1–3 hours on a GPU and can take more than a day on a normal laptop CPU. If you don't have a GPU, use Google Colab (Option A below). It's free.

---

## Option A: Google Colab (recommended, free GPU)

1. Go to <https://colab.research.google.com> and sign in with a Google account.
2. Click **New notebook**.
3. Turn on the GPU: **Runtime → Change runtime type → Hardware accelerator: T4 GPU → Save**.
4. Upload the two files: click the **folder icon** on the left sidebar, then the **upload icon**, and pick `group9_plantvillage.py` and `requirements.txt`.
5. In the first code cell, paste this and press **Shift + Enter**:

   ```python
   !pip install -q -r requirements.txt
   ```

6. In a new cell, do a **quick test run** (20% of the data, 3 epochs, about 15–25 minutes). This confirms everything works:

   ```python
   !python group9_plantvillage.py --subset 0.2 --epochs 3
   ```

7. If the test run finishes without errors, do the **full run**:

   ```python
   !python group9_plantvillage.py
   ```

8. Download the results (Colab deletes files when the session ends):

   ```python
   !zip -r outputs.zip outputs
   from google.colab import files
   files.download("outputs.zip")
   ```

> **Tip:** Colab can disconnect if the browser tab sits idle for a long time. Keep the tab open, and if you're disconnected, re-run from step 4. The dataset download is repeated each new session.

---

## Option B: Your own computer

Open a terminal (Command Prompt / PowerShell on Windows, Terminal on Mac/Linux) in the folder with the two files.

1. **(Optional but tidy) create a virtual environment:**

   Windows:
   ```powershell
   python -m venv venv
   venv\Scripts\activate
   ```

   Mac / Linux:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

2. **Install the libraries:**

   ```bash
   pip install -r requirements.txt
   ```

   If you have an NVIDIA GPU, install the GPU version of PyTorch first by following the command shown at <https://pytorch.org/get-started/locally/>, then run the line above.

3. **Quick test run:**

   ```bash
   python group9_plantvillage.py --subset 0.2 --epochs 3
   ```

4. **Full run:**

   ```bash
   python group9_plantvillage.py
   ```

The first run downloads the dataset (about 2 GB) into a `data/` folder. Later runs reuse it.

> **Windows note:** if you see an error mentioning `DataLoader` workers or "freeze_support", add `--workers 0` to the command.

---

## Useful options

Add any of these to the end of the `python group9_plantvillage.py` command:

| Option | What it does | Example |
|---|---|---|
| `--subset` | Use only part of the data (faster) | `--subset 0.2` |
| `--epochs` | Maximum training epochs per model (default 10) | `--epochs 5` |
| `--models` | Train only some models | `--models mobilenetv3 resnet50` |
| `--batch-size` | Lower it if you get "CUDA out of memory" (default 32) | `--batch-size 16` |
| `--workers` | Data loading processes (default 2) | `--workers 0` |
| `--image-folder` | Use a PlantVillage copy you already have (folder of class sub-folders) | `--image-folder path/to/color` |
| `--leaf-map` | Where `leaf-map.json` is, if it isn't in your PlantVillage copy | `--leaf-map path/to/leaf-map.json` |
| `--roc-only` | Draw the ROC charts from models already trained with this version, without retraining | `--roc-only` |
| `--predict` | Classify one leaf photo using the trained models | `--predict leaf.jpg` |

Model names for `--models`: `custom_cnn`, `mobilenetv3`, `resnet50`.

**Classify your own leaf photo** (after training has finished at least once):

```bash
python group9_plantvillage.py --predict my_leaf.jpg
```

It prints the top 3 predicted classes with confidence for each trained model.

---

## What you get (the `outputs/` folder)

| File | Contents |
|---|---|
| `model_comparison.csv` | **Main results table:** accuracy, macro-F1, precision, recall, epochs run, best epoch, size and speed for each model |
| `model_comparison_metrics.png` | Bar chart comparing the four metrics across the models |
| `model_comparison_efficiency.png` | Model size and inference speed side by side |
| `<model>_confusion_matrix.png` | Confusion matrix heat-map for each model (test set) |
| `<model>_confusion_matrix.csv` | The same confusion matrix as raw numbers |
| `<model>_classification_report.txt` | Precision, recall and F1 for every one of the 38 classes |
| `<model>_roc_<split>.png` | ROC curve for one model on one data split (train, val or test): nine charts in all |
| `roc_auc_summary.csv` | ROC-AUC values for every model and data split |
| `<model>_training_curves.png` | Loss, accuracy and macro-F1 per epoch (train vs validation) |
| `crop_health_report.csv` / `.png` | Per-crop share of diseased leaves, most common disease, suggested action |
| `data_split.csv` | Which split each photo and leaf went into |
| `class_distribution.png` | Number of training images per class |
| `<model>_best.pt` | The saved trained model weights |
| `training_history.json`, `class_names.json` | Raw training logs and class list |

The terminal also prints the comparison table, the best model by macro-F1, and the fastest model.

---

## How the project works (short version)

1. **Data split:** 70% training, 15% validation, 15% test (approximately), with every class kept in about the same proportion. PlantVillage has several photos of many leaves, so all photos of one leaf go into the same split. Otherwise the model could be tested on a leaf it has already seen, and the scores would be too high.
2. **Training:**
   - The **Custom CNN** is built and trained from scratch, as the baseline.
   - **MobileNetV3** and **ResNet50** start from ImageNet-pretrained weights. First only the new final layer trains (2 epochs), then the whole network is fine-tuned at a lower learning rate.
   - Each model keeps its best version (highest validation macro-F1) and stops early if it stops improving.
3. **Evaluation:** all models are tested on the same unseen test set.
4. **Link to yield and planning:** PlantVillage has disease labels, not harvest figures. Disease is a major cause of yield loss, so the best model's predictions are grouped by crop into a health report (low / moderate / high yield risk) that a farmer or extension officer could use to decide where to act first.

---

## Common problems

| Problem | Fix |
|---|---|
| `git: command not found` | Install Git from <https://git-scm.com>, or download the dataset manually from <https://github.com/spMohanty/PlantVillage-Dataset> and pass `--image-folder <path>/raw/color` |
| `leaf-map.json not found` | Download it from the same dataset page and add `--leaf-map <path to leaf-map.json>` |
| `CUDA out of memory` | Add `--batch-size 16` (or `8`) |
| Very slow, `Device: cpu` printed at the start | No GPU was found. Use Google Colab with a GPU, or use `--subset 0.2` for a smaller run |
| `No module named ...` | Run `pip install -r requirements.txt` again (inside the virtual environment if you made one) |
| Errors about DataLoader / workers on Windows | Add `--workers 0` |
| `Train the models first` when using `--predict` | Run training at least once in the same folder so `outputs/` exists |

---

## Group 9 members

| Name |
|---|
| Jabab Moses Moja |
| Iddrisu Suguru Saibu |
| Saliu Samed |
| Angel Gabriel |
| Abubakari Osman |
