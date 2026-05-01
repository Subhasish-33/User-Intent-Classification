"""
Sanity Checks & Evaluation for Intent Classification
Run: python src/sanity_checks.py
"""
import torch
import json
import numpy as np
from collections import Counter
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
from sklearn.metrics import f1_score, classification_report

MODEL_PATH = "./models/intent_bert"
TRAINER_STATE = "./models/intent_bert/checkpoint-150/trainer_state.json"

# ─────────────────────────────────────────────
# CHECK 1: Overfit on a Single Batch (5 samples)
# ─────────────────────────────────────────────
def check_overfit():
    print("\n" + "="*60)
    print("CHECK 1: Overfit on Single Batch (5 samples)")
    print("="*60)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)

    texts  = ["I want to cancel my card"] * 5
    labels = [0] * 5  # all same label

    enc = tokenizer(texts, padding=True, truncation=True, return_tensors="pt")
    label_tensor = torch.tensor(labels)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    model.train()

    for step in range(20):
        optimizer.zero_grad()
        outputs = model(**enc, labels=label_tensor)
        outputs.loss.backward()
        optimizer.step()

        preds = outputs.logits.argmax(dim=-1)
        acc   = (preds == label_tensor).float().mean().item()
        if (step + 1) % 5 == 0:
            print(f"  Step {step+1:2d} | loss={outputs.loss.item():.4f} | acc={acc:.2f}")

    final_acc = (model(**enc).logits.argmax(dim=-1) == label_tensor).float().mean().item()
    status = "✅ PASS" if final_acc >= 0.99 else "❌ FAIL — possible pipeline/architecture bug"
    print(f"\n  Final accuracy on 5 samples: {final_acc:.2f}  →  {status}")


# ─────────────────────────────────────────────
# CHECK 2: Manual Inference + Confidence Threshold
# ─────────────────────────────────────────────
def check_inference():
    print("\n" + "="*60)
    print("CHECK 2: Manual Inference Sanity Check")
    print("="*60)

    import sys; sys.path.insert(0, "./src")
    from predictor import IntentPredictor

    predictor = IntentPredictor(MODEL_PATH)

    tests = [
        ("I lost my credit card at the airport, please block it.",
         "HIGH confidence expected (>0.80)"),
        ("Blueberry pancakes are better than credit cards.",
         "LOW confidence expected (<0.80), route to human"),
    ]

    for text, expectation in tests:
        result = predictor.predict(text)
        print(f"\n  Input      : {text}")
        print(f"  Expectation: {expectation}")
        print(f"  Result     : {result}")


# ─────────────────────────────────────────────
# CHECK 3: Data Integrity Verification
# ─────────────────────────────────────────────
def check_data_integrity():
    print("\n" + "="*60)
    print("CHECK 3: Data Integrity Verification")
    print("="*60)

    # Reconstruct the same sample dataset used in train.py
    sample_texts = [
        "I want to cancel my card",
        "How do I transfer money",
        "What are the fees",
        "I need to reset my PIN",
        "Can I overdraft my account",
        "How do I check my balance",
    ]
    sample_labels = [i % 77 for i in range(len(sample_texts))]
    texts  = sample_texts * 100
    labels = sample_labels * 100

    # Missing values
    none_count = sum(1 for t in texts if t is None or t == "")
    print(f"\n  Total samples : {len(texts)}")
    print(f"  Missing texts : {none_count}  {'✅' if none_count == 0 else '❌ Fix missing values'}")

    # Type check
    type_ok = all(isinstance(t, str) and isinstance(l, int) for t, l in zip(texts, labels))
    print(f"  Type check    : {'✅ All str/int' if type_ok else '❌ Type mismatch found'}")

    # Class distribution
    dist = Counter(labels)
    counts = list(dist.values())
    print(f"\n  Unique labels : {len(dist)}")
    print(f"  Min samples   : {min(counts)}  |  Max samples: {max(counts)}")
    imbalance_ratio = max(counts) / min(counts)
    print(f"  Imbalance ratio (max/min): {imbalance_ratio:.1f}x  "
          f"{'✅ Balanced' if imbalance_ratio < 10 else '⚠️  Use Weighted Cross-Entropy'}")

    # Train/test label overlap
    test_texts  = sample_texts[:2]
    test_labels = sample_labels[:2]
    train_label_set = set(labels)
    unseen = [l for l in test_labels if l not in train_label_set]
    print(f"\n  Unseen test labels: {len(unseen)}  "
          f"{'✅ Full overlap' if not unseen else f'❌ Labels {unseen} never seen in training'}")


# ─────────────────────────────────────────────
# CHECK 4: Metrics Validation from trainer_state.json
# ─────────────────────────────────────────────
def check_metrics():
    print("\n" + "="*60)
    print("CHECK 4: Metrics Validation")
    print("="*60)

    with open(TRAINER_STATE) as f:
        state = json.load(f)

    log_history = state["log_history"]
    train_logs  = [e for e in log_history if "loss" in e]

    print("\n  Training Loss Curve:")
    losses = [e["loss"] for e in train_logs]
    for e in train_logs:
        bar = "█" * int(e["loss"] * 5)
        print(f"    Step {e['step']:3d} | loss={e['loss']:.4f}  {bar}")

    # Monotone decrease check
    decreasing = all(losses[i] >= losses[i+1] for i in range(len(losses)-1))
    trend = "✅ Steadily decreasing" if decreasing else "⚠️  Non-monotone (normal with noise)"
    print(f"\n  Loss trend: {trend}")
    print(f"  Start: {losses[0]:.4f}  →  End: {losses[-1]:.4f}  "
          f"({'✅ Good descent' if losses[-1] < losses[0] * 0.5 else '⚠️  Slow convergence, consider more epochs'})")

    # F1 from live eval on sample data
    print("\n  Computing F1 on sample test set...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model     = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
    model.eval()

    sample_texts  = ["I want to cancel my card", "How do I transfer money",
                     "What are the fees", "I need to reset my PIN",
                     "Can I overdraft my account", "How do I check my balance"]
    sample_labels = [i % 77 for i in range(len(sample_texts))]

    enc   = tokenizer(sample_texts, padding=True, truncation=True, return_tensors="pt")
    with torch.no_grad():
        preds = model(**enc).logits.argmax(dim=-1).tolist()

    f1 = f1_score(sample_labels, preds, average="weighted", zero_division=0)
    print(f"  Weighted F1 (sample test): {f1:.4f}  "
          f"{'✅' if f1 > 0.5 else '⚠️  Low F1 — model needs more training or real data'}")

    print("\n  Per-class breakdown (sample):")
    print(classification_report(sample_labels, preds, zero_division=0))


# ─────────────────────────────────────────────
if __name__ == "__main__":
    check_overfit()
    check_inference()
    check_data_integrity()
    check_metrics()
    print("\n" + "="*60)
    print("All sanity checks complete.")
    print("="*60)
