# AI Resume Analyzer 🚀

An AI-powered Resume Analyzer built using **Machine Learning, NLP, and Streamlit** that predicts the most suitable job role from a resume.

This project analyzes resume text and provides:

* Predicted Role using Deep Learning
* AI Suggested Role using keyword intelligence
* Resume PDF parsing and analysis

---

# 📌 Features

✔ Upload Resume in **PDF format**
✔ Extract text from resume automatically
✔ **Deep Learning Model** predicts job role
✔ **AI Keyword Engine** suggests role based on skills
✔ Clean **Streamlit Web Interface**
✔ Easy to deploy on **Azure / Cloud**

---

# 🧠 How It Works

1. User uploads a resume PDF
2. Text is extracted using **PDFPlumber**
3. Resume text is preprocessed
4. Text is converted to sequences using **Tokenizer**
5. Deep Learning model predicts the job category
6. Keyword based AI system analyzes skills
7. Final role recommendation is displayed

---

# 🛠 Tech Stack

**Programming Language**

Python

**Libraries**

TensorFlow
Scikit-learn
Pandas
NumPy
NLTK

**Framework**

Streamlit

**Tools**

GitHub
Azure App Service
VS Code

---

# 📂 Project Structure

```
resume_project
│
├── app
│   └── app.py
│
├── data
│   └── resume_dataset.csv
│
├── model
│   ├── resume_model.h5
│   ├── tokenizer.pkl
│   └── label_encoder.pkl
│
├── utils
│   └── preprocess.py
│
├── requirements.txt
├── Dockerfile
└── README.md
```

---

# ⚙ Installation

Clone the repository

```
git clone https://github.com/adarshsingh6622-source/AI-Resume-Analyzer.git
```

Move into project folder

```
cd AI-Resume-Analyzer
```

Install dependencies

```
pip install -r requirements.txt
```

Run the application

```
streamlit run app/app.py
```

---

# 🖥 Example Output

```
Predicted Role
Data Scientist

AI Suggested Role
Machine Learning Engineer
```

---

# ☁ Deployment

This project can be deployed using:

Azure App Service
Docker
Streamlit Cloud

---

# 📊 Model Details

Model Type: Deep Learning (LSTM)
Tokenizer: Keras Tokenizer
Loss Function: Sparse Categorical Crossentropy
Optimizer: Adam

---

# 👨‍💻 Author

Adarsh Singh

Aspiring Data Scientist | Machine Learning Enthusiast

---

# ⭐ If you like this project

Give it a **Star ⭐ on GitHub**
