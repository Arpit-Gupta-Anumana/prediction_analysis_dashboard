# Prediction Analysis Dashboard

Streamlit dashboard for browsing, comparing, and analyzing ECG LVEF prediction results across multiple datasets.

## Features

- **Overview** — summary table, AUC bar chart, sensitivity vs specificity scatter
- **Dataset Detail** — prevalence, score distributions, confusion matrix, ROC curve
- **Error Analysis** — browse FP/FN cases with images, downloadable error tables
- **Comparison** — multi-dataset overlaid ROC curves, grouped metric bars, prevalence comparison
- **Threshold Explorer** — interactive threshold slider with live metrics sweep
- **Run Predictions** — run the full YOLO crop → LVEF predict pipeline from the GUI

## Setup

```bash
# 1. Clone
git clone <repo-url>
cd prediction_analysis_dashboard

# 2. Install dependencies (into your existing venv or a new one)
pip install -r requirements.txt

# 3. Edit config.yaml with your paths
#    - results_dir: where prediction results live (each subfolder = one dataset)
#    - python_bin: python with torch/streamlit installed
#    - ecg_repo: path to ecg_image_analysis repo (for predict.py)
#    - yolov9_path / yolo_weights: for DEID cropping
cp config.yaml config.yaml.bak
nano config.yaml

# 4. Run
python -m streamlit run app.py
```

## Config

All paths are in `config.yaml`. Key fields:

| Field | Description |
|-------|-------------|
| `results_dir` | Root folder for results. Each dataset is a subfolder with `test_metrics/metrics.json` |
| `python_bin` | Python interpreter with torch, streamlit, etc. |
| `ecg_repo` | Path to `ecg_image_analysis` repo containing `predict.py` |
| `model_name` | Model subfolder under `ecg_repo/models/` |
| `yolov9_path` | Path to YOLOv9 standalone repo |
| `yolo_weights` | Path to YOLO `.pt` weights |
| `threshold` | Classification threshold (default: 0.2417 from Youden-J validation) |

## Results Directory Structure

```
results_dir/
├── dataset_1/
│   ├── Cropped/              # YOLO-cropped images
│   ├── dataset_1.csv         # Input CSV for predict.py
│   └── test_metrics/
│       ├── metrics.json      # AUC, sensitivity, specificity, etc.
│       └── detailed_predictions.csv  # Per-sample predictions
├── dataset_2/
│   └── ...
```

## Running on a New Server

1. Copy this repo
2. Set up a Python env with `requirements.txt` + `ecg_image_analysis` repo + YOLOv9
3. Edit `config.yaml` to point to local paths
4. `python -m streamlit run app.py --server.port 8502`

## Running in tmux (persistent)

```bash
tmux new-session -d -s dashboard "python -m streamlit run app.py --server.port 8502 --server.address 0.0.0.0"
```
