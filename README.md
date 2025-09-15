# BERT Text Classification

I learnt this during one of my training.  
I am uploading it to GitHub to showcase what I have learnt.

---

## 📂 Project Contents

- **`data_collector.py`** – Handles data loading (from CSV or toy dataset), text cleaning, tokenization, and vectorization.  
- **`model_builder.py`** – Builds a TensorFlow BERT sequence classification model, includes training, evaluation, saving, and loading utilities.  
- **`example_usage.py`** – Demonstrates end-to-end pipeline: data collection, preprocessing, model training, evaluation, and saving.  
- **`test_code.py`** – Provides a small test harness for classification and model evaluation (uses sample sentences).  
- **`requirements.txt`** – Lists dependencies (TensorFlow, Transformers, scikit-learn, pandas, etc.).  
- **`readme.md`** – Documentation file (this file).  

---

## ⚙️ Setup Instructions

### 1. Clone the repository
```bash
git clone https://github.com/angseesiang/Bert_text_classification.git
cd Bert_text_classification
```

### 2. Create a virtual environment
```bash
python -m venv venv
source venv/bin/activate   # Linux/Mac
venv\Scripts\activate      # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

Dependencies include:
- tensorflow
- transformers
- scikit-learn
- tf-keras
- safetensors
- pandas
- torch

---

## 🚀 Running the Project

### Example Training Run
To execute the end-to-end pipeline and train a classifier:
```bash
python example_usage.py
```

This will:
- Collect and preprocess data  
- Train a BERT-based classifier  
- Evaluate performance  
- Save the trained model into a new **`model/bert_text_classifier` directory**

The `model/bert_text_classifier` directory contains the fine-tuned BERT model weights, configuration files, and tokenizer data. It can later be loaded for inference or further training.

---

### Testing with Sample Data
After training and saving a model, you can run quick tests with predefined sentences:
```bash
python test_code.py
```

Output will display model accuracy for the test samples.

---

## 📝 Notes
- If no CSV dataset is provided, the pipeline falls back to a **toy dataset** for demonstration purposes.  
- Modify `data_collector.collect_data(data_source="your_dataset.csv")` to use your own labeled dataset (`text,label` columns).  
- GPU is recommended for faster training. Ensure CUDA toolkit is installed if using NVIDIA GPUs.  
