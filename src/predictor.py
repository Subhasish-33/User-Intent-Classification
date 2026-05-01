import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

class IntentPredictor:
    def __init__(self, model_path):
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path)
        self.labels = self.model.config.id2label

    def predict(self, text):
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, padding=True)
        with torch.no_grad():
            logits = self.model(**inputs).logits
        
        probs = torch.softmax(logits, dim=1)
        confidence, pred_idx = torch.max(probs, dim=1)
        
        intent = self.labels[pred_idx.item()]
        
        # Confidence threshold calibrated for 77-class softmax (random baseline = 1/77 ≈ 0.013)
        # 0.30 separates clear intent (>0.30) from ambiguous queries
        if confidence.item() < 0.30:
            return f"LOW CONFIDENCE ({confidence.item():.2f}): Route to Human Review. Detected: {intent}"
        
        return {"intent": intent, "confidence": round(confidence.item(), 4)}

if __name__ == "__main__":
    # Test it
    # predictor = IntentPredictor("./models/intent_bert")
    # print(predictor.predict("How long does it take for my new card to arrive?"))
    pass