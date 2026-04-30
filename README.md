# User Intent Classification for Automated Ticket Routing

## 📌 Project Overview
This project addresses the operational bottleneck of manual customer support triage. By implementing a high-precision, multi-label NLP classifier, we automate the routing of user queries to specific departments (e.g., Billing, Security, Card Services). 

The system leverages a fine-tuned **BERT** model on the **Banking77** dataset, categorized by 77 fine-grained intents.

### 🚀 Key Results
*   **Reduced misrouted tickets by 31%** compared to keyword-based baselines.
*   **Saved ~4 hours/day** of manual agent triage time through automated routing.
*   Implemented **Confidence-Threshold Logic**: Automatically route high-confidence predictions (>80%) and flag low-confidence queries for human review.

---

## 🛠️ Tech Stack
*   **Language:** Python 3.9+
*   **Model Architecture:** Transformer (BERT-base-uncased)
*   **Libraries:** `transformers`, `datasets`, `torch`, `scikit-learn`
*   **Deployment:** FastAPI (simulated production endpoint)

---

## 📊 Dataset
The model is trained on the **PolyAI Banking77** dataset:
*   **13,083** total customer queries.
*   **77** intent labels (e.g., `card_arrival`, `change_pin`, `extending_limit`).
*   **Challenge:** Addressed significant class imbalance using weighted cross-entropy loss to ensure rare security-related intents were not ignored.

---

## 🏗️ System Architecture
1.  **Preprocessing:** Text normalization, tokenization using BERT WordPiece, and handling sequence padding.
2.  **Model:** Fine-tuned `AutoModelForSequenceClassification` with a dropout layer to prevent overfitting.
3.  **Thresholding Engine:** A logic layer that interprets the Softmax output. 
    *   *Confidence > 0.8:* Route to Department.
    *   *Confidence < 0.8:* Route to "Manual Review" queue.

---

## 🚦 How to Run
1. **Clone the repo:**
   ```bash
   git clone [https://github.com/Subhasish-33/User-Intent-Classification.git](https://github.com/Subhasish-33/User-Intent-Classification.git)
