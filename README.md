# 🔍 ANOMALY LENS — Multimodal Edge AI for Visual Quality Inspection with RAG-Powered Root Cause Analysis

A multimodal AI system designed for real-time visual quality inspection on edge devices, combining YOLOv8-based anomaly detection with Retrieval-Augmented Generation (RAG) for intelligent root cause analysis.

---

## 🚀 Features

- **YOLOv8 Classification** — Detects surface defects (bent, color, flip, scratch, etc.) from images
- **Edge AI Ready** — Supports ONNX export for deployment on edge hardware
- **RAG-Powered Analysis** — Uses retrieval-augmented generation to explain anomalies and suggest corrective actions
- **Streamlit Dashboard** — Interactive UI for uploading images, viewing predictions, and exploring root causes
- **MVTec-style Dataset Support** — Works with industrial defect datasets (e.g., metal nut)

---

## 🗂️ Project Structure

```
├── app.py                    # Main Streamlit application
├── step1_prepare_dataset.py  # Dataset preparation & augmentation
├── step2_train.py            # YOLOv8 model training
├── step3_test.py             # Model evaluation & testing
├── step4_onnx_export.py      # Export trained model to ONNX format
├── model_path.json           # Stores path to the best trained model
└── .gitignore
```

---

## 🛠️ Setup & Installation

### Prerequisites
- Python 3.9+
- pip

### Install Dependencies

```bash
pip install ultralytics streamlit opencv-python-headless pillow langchain faiss-cpu sentence-transformers
```

### Dataset

This project uses the [MVTec Anomaly Detection Dataset](https://www.mvtec.com/company/research/datasets/mvtec-ad) (metal nut category). Download it and place the data under `metal_nut/`.

---

## ▶️ Usage

### Step 1 — Prepare Dataset
```bash
python step1_prepare_dataset.py
```

### Step 2 — Train Model
```bash
python step2_train.py
```

### Step 3 — Evaluate Model
```bash
python step3_test.py
```

### Step 4 — Export to ONNX
```bash
python step4_onnx_export.py
```

### Run the App
```bash
streamlit run app.py
```

---

## 🧠 How It Works

1. **Image Input** — User uploads an image via the Streamlit UI
2. **Defect Detection** — YOLOv8 classifies the image (good / defect type)
3. **RAG Query** — The detected defect type is used to retrieve relevant knowledge
4. **Root Cause Analysis** — A generative model explains the defect and suggests fixes

---

## 📊 Dataset Classes

| Class     | Description                  |
|-----------|------------------------------|
| `good`    | No defect                    |
| `bent`    | Physically deformed part     |
| `color`   | Color inconsistency          |
| `flip`    | Orientation defect           |
| `scratch` | Surface scratch              |

---

## 📄 License

This project is developed as a Final Year Academic Project. Dataset usage is subject to the [MVTec License](https://www.mvtec.com/company/research/datasets/mvtec-ad).

---

## 👤 Author

**Ambrish** — Final Year Project, 2026
