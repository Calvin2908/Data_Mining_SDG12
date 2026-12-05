# Product Review Sentiment Analysis

## Project Overview

This project applies Text Mining and Natural Language Processing (NLP)
techniques to classify customer product reviews into positive and
negative sentiments.

The project uses TF-IDF for text representation and compares two
machine learning classification algorithms. The selected model is
integrated into a Streamlit web application for interactive sentiment
prediction.

## Sustainable Development Goal

SDG 12 – Responsible Consumption and Production

The project supports responsible consumption and production by
helping businesses identify customer complaints and potential
product quality issues.

## Dataset

- Dataset: Sentiment Labelled Sentences
- Source: UCI Machine Learning Repository
- Selected dataset: Amazon product reviews
- Original records: 1,000
- Records after preprocessing: 983
- Target classes: Positive (1) and Negative (0)

Dataset link:
https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences

## Machine Learning Models

- Multinomial Naive Bayes
- Logistic Regression

## Model Performance

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|
| Multinomial Naive Bayes | 80.71% | 80.82% | 80.73% | 80.70% |
| Logistic Regression | 77.66% | 77.71% | 77.67% | 77.66% |

Multinomial Naive Bayes was selected as the final classification
model based on its validation and testing performance.

## Project Files

| File | Description |
|---|---|
| data/amazon_cells_labelled.txt | Original dataset |
| Main.ipynb | Data preprocessing, model training and evaluation |
| app.py | Streamlit web application |
| pipeline.joblib | Trained model and TF-IDF vectoriser |
| requirements.txt | Required Python libraries |
| README.md | Project documentation |

## Installation and Configuration

1. Download or clone the GitHub repository.

2. Open the project folder in PyCharm or another Python IDE.

3. Install the required libraries using the terminal.

```bash
python -m pip install -r requirements.txt
```

4. Ensure that pipeline.joblib is located in the same directory
   as app.py.

## Running the Application

Execute the following command in the project directory.

```bash
python -m streamlit run app.py
```

Open the application in your browser at:

https://calvin-sdg12-sentiment.streamlit.app

## Application Features

- Accept customer product reviews.
- Classify reviews into positive or negative sentiments.
- Display sentiment prediction results.
- Validate empty input and unrecognised words.

## Limitations

The classification model may incorrectly predict reviews containing
negation, unfamiliar vocabulary or mixed sentiments. The application
currently supports English customer reviews and binary sentiment
classification.

## Published Application

Insert Streamlit application link after deployment.

## Author

Calvin Ng Wei Keong

## Dataset Reference

Kotzias, D. (2015). Sentiment Labelled Sentences.
UCI Machine Learning Repository.

https://doi.org/10.24432/C57604
