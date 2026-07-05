# 📧 Spam Email Classifier

A Machine Learning based web application that classifies emails as **Spam** or **Not Spam** using Natural Language Processing (NLP) and Flask.

## 🚀 Features

- Detects Spam and Non-Spam emails
- Simple and user-friendly web interface
- Machine Learning model using Scikit-learn
- Fast prediction
- 97% Accuracy

## 🛠 Technologies Used

- Python
- Flask
- Pandas
- Scikit-learn
- Joblib
- HTML
- CSS

## 📂 Project Structure

```
Spam-Email-Classifier/
│
├── app.py
├── train_model.py
├── spam.csv
├── model.pkl
├── vectorizer.pkl
├── requirements.txt
│
├── templates/
│   └── index.html
│
├── static/
│   └── style.css
│
└── README.md
```

## ▶️ How to Run

1. Install dependencies

```
pip install -r requirements.txt
```

2. Train the model

```
py train_model.py
```

3. Run the application

```
py app.py
```

4. Open in browser

```
http://127.0.0.1:5000
```

## 📊 Model

- TF-IDF Vectorizer
- Multinomial Naive Bayes
- Accuracy: 97%

## 👨‍💻 Author

**Mansi Kaushik**