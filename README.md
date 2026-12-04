# 🇧🇷 PyTorch ID Parser: Data Extraction from Brazilian Driver's Licenses (CNH)

> **Status:** Completed ✅  
> **Model:** Faster R-CNN (ResNet50)  
> **Dataset:** 100% Synthetic (Fake Data)  
> **OCR:** EasyOCR (PT-BR)

This project is a **complete Computer Vision pipeline** for extracting data from **Brazilian National Driver's Licenses (CNH - Carteira Nacional de Habilitação)**. The system uses **Deep Learning (Faster R-CNN)** trained entirely on **synthetic data** to detect fields, followed by geometric filters and OCR for text reading.

The key differentiator is the **synthetic data generation**, which eliminates the need to annotate sensitive real data (LGPD/Privacy) and makes it possible to create thousands of fake CNHs with variations in background, fonts and positions for robust training.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=for-the-badge&logo=python&logoColor=ffdd54)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![OCR](https://img.shields.io/badge/OCR-EasyOCR-green?style=for-the-badge)
![Privacy](https://img.shields.io/badge/Privacy-Synthetic_Data-orange?style=for-the-badge)

---

## 🗂️ Project Structure

```text
pytorch-id-parser/
│
├── assets/              # Templates and Fonts
│
├── configs/
│   └── config.yaml  # Training settings
│
├── data/                # (GitIgnored) Generated data
│
├── notebooks/           # Exploratory analyses
│
├── src/
│   ├── synthetic_gen.py   # Fake CNH generator
│   ├── augment.py         # Augmentation pipeline (Albumentations)
│   ├── dataset.py         # PyTorch Dataset Class
│   ├── train.py           # Training Loop
│   ├── predict.py         # Detection Visualization
│   ├── ocr_pipeline.py    # Final Pipeline (Detection + OCR)
│   └── debug_utils.py     # Debugging utilities
│
└── README.md           # This file
```

---

## 🛠️ Technologies Used

### 🔹 Deep Learning

- **PyTorch:** Deep Learning framework
- **Torchvision:** Pre-trained Faster R-CNN (ResNet50)
- **Object Detection:** Field localization (Name, CPF, RG, etc.)

### 🔹 Synthetic Data

- **Pillow (PIL):** Fake CNH generation
- **Albumentations:** Advanced augmentation pipeline
- **Variations:** Backgrounds, fonts, positions, rotations

### 🔹 OCR

- **EasyOCR:** Optical character recognition (PT-BR)
- **Post-processing:** Regex for validating CPF, RG, etc.

### 🔹 Geometric Processing

- **NumPy:** Bounding box calculations
- **Aspect Ratio Filtering:** Field differentiation
- **NMS (Non-Maximum Suppression):** Duplicate removal

---

## 🚀 Features

### 🔹 1. Synthetic Data Generation

**Generation Engine:**
- Creates pixel-perfect fake CNHs
- Variations of names, CPFs, RGs (random)
- Multiple fonts and sizes
- Slightly varied positions
- Textured backgrounds

**Advantages:**
- ✅ No real data exposed
- ✅ Full control over variations
- ✅ Automatically generated annotations
- ✅ Scalable to millions of examples

---

### 🔹 2. Object Detection (Faster R-CNN)

**Architecture:**
- **Backbone:** Pre-trained ResNet50 (COCO)
- **RPN:** Region Proposal Network
- **ROI Heads:** Box classification and refinement

**Fast Convergence:**
- 📊 ~5 epochs to converge
- ✅ High-quality synthetic data

---


## 🧠 Technical Challenges Overcome

### 🔹 1. Parentage ("Filiação") Box

**Problem:** The "Filiação" (parentage) field has two lines (Father and Mother) whose lengths vary independently. A fixed box cut off long names. 
**Solution:** Implemented mathematical logic that detects the extent of the upper and lower lines and creates a Bounding Box covering the geometric union of both.

---

### 🔹 2. Rotation Invariance

**Problem:** Scanned documents may be in portrait or landscape orientation.
**Solution:** An Augmentation pipeline including RandomRotate90, forcing the model to learn the document's features regardless of orientation.

---

### 🔹 3. Geometry Filters

**Problem:** Side stripes and graphic elements were being mistaken for text fields. 
**Solution:** Applied Aspect Ratio Filtering. Legitimate text fields have a specific Width/Height ratio. The system automatically discards detections that deviate from this geometry (e.g., vertical boxes on fields that should be horizontal).
---

## ⚙️ How to Run

### 🔹 1. Installation

```bash
git clone [https://github.com/oalvarobraz/PyTorch-ID-Parser.git](https://github.com/oalvarobraz/PyTorch-ID-Parser.git)
cd PyTorch-ID-Parser

pip install -r requirements.txt
```

### 🔹 2. Generate the Synthetic Dataset

The script generates fake CNHs and annotations (JSON):

```bash
python src/synthetic_gen.py
```

**Apply augmentations:**

```bash
# Distortions, noise and rotations
python src/augment.py
```

### 🔹 3. Train the Model

Trains the Faster R-CNN (~5 epochs to converge):

```bash
python src/train.py
```

**Why it converges quickly:**
- ✅ High-quality synthetic data
- ✅ Perfect annotations (no noise)
- ✅ Controlled variations

### 🔹 4. Data Extraction (Inference)

Complete pipeline: Detection + OCR

```bash
python src/orc_pipeline.py
```

**Output:**
```json
{
  "nome": "JOÃO DA SILVA SANTOS",
  "cpf": "123.456.789-00",
  "rg": "12.345.678-9",
  "validade": "31/12/2025",
  "filiacao": "JOSÉ SANTOS MARIA DA SILVA"
}
```

**Visualize detections:**

```bash
python src/predict.py
```


## 🚀 Roadmap: Next Steps

### 🔹 1. Support for Multiple Documents

- [ ] RG (Identity Card)
- [ ] Passport
- [ ] Voter ID Card (Título de Eleitor)

### 🔹 2. OCR Improvements

- [ ] Robust Regex post-processing
- [ ] Check-digit validation (CPF)
- [ ] Spelling correction for names

### 🔹 3. Deployment

- [ ] REST API with FastAPI
- [ ] Web interface for uploads
- [ ] Containerization with Docker

### 🔹 4. Performance

- [ ] Model quantization (INT8)
- [ ] ONNX export
- [ ] Inference on edge devices

---

## ✅ Key Takeaways

- **Synthetic Data:** An elegant solution to privacy problems
- **Faster R-CNN:** Excellent for object detection in documents
- **Aspect Ratio Filtering:** Crucial for eliminating false positives
- **Albumentations:** Heavy augmentation improves generalization
- **Fast Convergence:** High-quality synthetic data sped up training
- **Dynamic Parentage Field:** Custom logic for variable-size boxes

---

## 🎯 Conclusion

**PyTorch ID Parser** successfully demonstrates the application of **Deep Learning** to document data extraction, using **100% synthetic data** to work around privacy concerns.

**Achievements:**
- ✅ Complete pipeline: Generation → Training → Inference → OCR
- ✅ No real data used (LGPD-compliant)
- ✅ Robustness to rotations and distortions
- ✅ Geometric filters reduce false positives

**Practical Applications:**
- 🏦 Digital onboarding (banks, fintechs)
- 🏥 Patient registration (hospitals)
- 🚗 Car rental companies
- 📱 Identity verification apps

This project serves as a **case study** in Document AI and demonstrates skills in **Computer Vision, Object Detection and Privacy-Preserving ML**.

---

## 📌 Author

**Álvaro Braz**

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0077B5?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/alvaro-braz-cunha)

Project developed for **study, research and professional portfolio purposes in Computer Vision and Document AI**.

---

## 🙏 Acknowledgments

- **PyTorch & Torchvision:** An exceptional Deep Learning framework
- **EasyOCR:** A robust open-source OCR library
- **Albumentations:** A state-of-the-art augmentation pipeline
- **Faker:** Realistic synthetic data generation

---

## ⚠️ Legal Notice

This project uses **100% synthetic data** (fake CNHs generated programmatically). No real documents were used.

**Responsible Use:**
- 🔒 Respect the LGPD (Brazil's General Data Protection Law) and privacy laws
- ✅ Use only for educational/research purposes
- ❌ Do not use for fraud or illegal purposes
- 📋 Always obtain consent before processing real documents
