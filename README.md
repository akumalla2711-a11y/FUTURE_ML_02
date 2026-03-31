# Customer Support Ticket Classification (NLP)

## Project Overview
This project is an end-to-end Machine Learning pipeline designed to automate the triage of customer support tickets. By leveraging Natural Language Processing (NLP), the system analyzes raw customer complaints and automatically predicts:
1. **Ticket Category** (e.g., Refund Request, Technical Issue, Billing)
2. **Urgency/Priority** (e.g., Low, High, Critical)

*Developed as part of the Future Interns Machine Learning track (Task 2).*

## Business Impact
* **Automated Triage:** Instantly routes tickets to the correct department, significantly reducing manual sorting time.
* **SLA Compliance:** Automatically detects urgent language (e.g., "hacked", "immediately") and flags tickets as High Priority, ensuring rapid responses to critical issues.
* **Scalability:** Replaces manual reading with an inference pipeline capable of processing thousands of text-based complaints in milliseconds.

## Technology Stack
* **Language:** Python
* **NLP & Text Processing:** `spaCy`, `Regular Expressions (re)`
* **Feature Extraction:** `scikit-learn` (TF-IDF Vectorizer with Bigrams)
* **Machine Learning:** `scikit-learn` (Random Forest Classifiers)
* **Data Visualization:** `matplotlib` (Confusion Matrix)

## Pipeline Architecture
1. **Data Preprocessing:** Cleans raw text by stripping punctuation/numbers via Regex, removing stop words, and applying `spaCy` Lemmatization to extract root words.
2. **Vectorization:** Converts English text into mathematical matrices using TF-IDF (`ngram_range=(1,2)`).
3. **Model Training:** Trains dual Random Forest models (one for Category, one for Priority) utilizing `class_weight='balanced'` to handle dataset imbalances.
4. **Evaluation:** Measures performance using Accuracy, Precision, Recall, F1-Scores, and visualizes the results using Confusion Matrices to analyze categorical overlap.
5. **Live Inference:** Features a production-ready `predict_ticket()` function equipped with dependency checks and edge-case validation (empty strings, symbols) for real-time ticket sorting.

## How to Run Locally

**1. Clone the repository:**
```bash
git clone [https://github.com/akumalla2711-a11y/FUTURE_ML_02.git](https://github.com/akumalla2711-a11y/FUTURE_ML_02.git)
cd FUTURE_ML_02

Install dependencies:
pip install pandas scikit-learn spacy matplotlib
python -m spacy download en_core_web_sm

Run the Project:
Open Support_Ticket_Classification.ipynb in Jupyter Notebook. Run the cells
sequentially from top to bottom to load the dataset, train the models, generate the evaluation
charts, and test the live inference engine.
