# 🛍️ AI Product Description Generator using GPT-2

Generate product descriptions using a fine-tuned GPT-2 language model built with Hugging Face Transformers and PyTorch.

---

## 📌 Overview

This project demonstrates the complete workflow of fine-tuning OpenAI's GPT-2 model for product description generation. The model was trained on the Flipkart Product Dataset and deployed using a Streamlit web application.

The project covers:

- Data preprocessing
- GPT-2 fine-tuning
- Model evaluation
- Interactive Streamlit application
- Text generation using custom prompts

---

## 🚀 Features

- Fine-tuned GPT-2 model
- Product description generation
- Interactive Streamlit interface
- GPU training support
- Automatic inference
- Download generated descriptions
- BLEU, ROUGE and Perplexity evaluation
- Clean and modular project structure

---

## 🛠️ Tech Stack

| Category | Technologies |
|----------|--------------|
| Programming Language | Python |
| Deep Learning | PyTorch |
| NLP | Hugging Face Transformers |
| Model | GPT-2 |
| Dataset | Flipkart Product Dataset |
| Frontend | Streamlit |
| Evaluation | BLEU, ROUGE, Perplexity |

---

## 📂 Project Structure

```
AI_Product_Description_Generator/

│── app.py
│── requirements.txt
│── README.md
│── .gitignore

├── dataset/
│   ├── train.csv
│   ├── test.csv

├── model/
│   ├── config.json
│   ├── model.safetensors
│   ├── tokenizer.json
│   ├── tokenizer_config.json
│   ├── generation_config.json
│   ├── vocab.json
│   ├── merges.txt

├── src/
│   ├── preprocess.py
│   ├── dataset.py
│   ├── train.py
│   ├── inference.py
│   └── evaluate.py

└── screenshots/
```

---

## 📊 Dataset

**Dataset Used**

- Flipkart Product Dataset

The dataset contains:

- Product Name
- Category
- Brand
- Product Description
- Product Specifications

During preprocessing, missing values were removed and the data was split into training and testing sets.

---

## 🧠 Model

Pre-trained Model:

**GPT-2**

Fine-tuning Framework:

- Hugging Face Transformers
- PyTorch

Training Details

- Epochs: 3
- GPU: NVIDIA RTX 3050 6GB
- Optimizer: AdamW
- Learning Rate: 5e-5

---

## 📈 Evaluation

| Metric | Score |
|---------|-------|
| BLEU | 0.5965 |
| ROUGE-L | 0.7257 |
| Perplexity | 1.97 |
| Training Loss | 0.6779 |

---

## 💻 Streamlit Application

The project includes an interactive web application where users can:

- Enter Product Name
- Enter Category
- Enter Brand
- Generate AI-powered product descriptions
- Download generated descriptions

---

## 📷 Screenshots

### Home Page

> Add screenshot here

```
screenshots/home.png
```

---

### Generated Description

> Add screenshot here

```
screenshots/output.png
```

---

### Evaluation Results

> Add screenshot here

```
screenshots/evaluation.png
```

---

## ⚠️ Current Limitation

The model was trained on the Flipkart Product Dataset.

Since the dataset primarily contains marketplace-style listings, the generated text may include phrases such as:

- Free Shipping
- Cash on Delivery
- Only Genuine Products
- Replacement Guarantee

This behavior reflects the writing style present in the training data.

---

## 🔮 Future Improvements

- Train on a cleaner e-commerce description dataset
- Fine-tune larger language models (GPT-Neo, LLaMA, Mistral)
- Deploy on Hugging Face Spaces
- Add multilingual product description generation
- Integrate with an e-commerce platform

---

## ▶️ Installation

Clone the repository

```bash
git clone https://github.com/yourusername/AI_Product_Description_Generator.git
```

Move into the project

```bash
cd AI_Product_Description_Generator
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the application

```bash
streamlit run app.py
```

---

## 👨‍💻 Author

**Ashik Kumar**

