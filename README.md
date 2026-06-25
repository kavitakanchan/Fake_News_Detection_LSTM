# Fake_News_Detection_LSTM
# Fake News Detection System using Deep Learning & NLP

An Artificial Intelligence project built using TensorFlow, Keras, and Natural Language Processing (NLP) techniques to identify and classify fake news from political textual data.

## 🚀 Project Overview
This project utilizes a Hybrid Deep Learning approach containing **Convolutional Neural Networks (CNN)** and **Long Short-Term Memory (LSTM)** networks to detect the truthfulness of news articles. Pre-trained **GloVe (Global Vectors for Word Representation)** word embeddings are used to capture the deep contextual semantic meanings of words.

## 🛠️ Tech Stack & Libraries
* **Language:** Python
* **Framework:** TensorFlow, Keras
* **Libraries:** Pandas, NumPy, Scikit-Learn
* **NLP Techniques:** Tokenization, Padding, Pre-trained Word Embeddings (GloVe 50d)
* **Core Models:** 1D Convolutional Layer (Conv1D), LSTM (Recurrent Neural Network)

## 🏗️ Model Architecture
1. **Embedding Layer:** Pre-trained GloVe weights (`glove.6B.50d.txt`)
2. **Dropout Layer (0.2):** To prevent overfitting
3. **Conv1D Layer:** To extract local sequential text features (64 filters, kernel size 5)
4. **MaxPooling1D Layer:** Downsampling features (pool size 4)
5. **LSTM Layer (64 units):** Captures long-term dependencies and sequence order in news titles
6. **Dense Output Layer:** Sigmoid activation for binary classification (0 for REAL, 1 for FAKE)

## 📊 Results & Performance
* **Training Accuracy:** ~97% (50 Epochs)
* **Validation Accuracy:** ~75%

## 📂 Dataset Source
The model was trained on the standard Fake News Dataset available on Kaggle, mapping news headings to their respective truth values.
