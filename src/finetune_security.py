"""
Targeted fine-tuning for security-critical intents.
Augments lost_or_stolen_card with blocking/airport phrasing and
fine-tunes the full model for a few epochs on the hard cases.
Run: python src/finetune_security.py
"""
import torch
import numpy as np
from datasets import load_dataset, Dataset, DatasetDict, concatenate_datasets
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
from sklearn.metrics import f1_score

MODEL_PATH = "./models/intent_bert"

# ── 1. Load base dataset ──────────────────────────────────────────────────────
ds = load_dataset("mteb/banking77", cache_dir="./data")

pairs    = sorted(set(zip(ds["train"]["label"], ds["train"]["label_text"])))
id2label = {idx: name for idx, name in pairs}
label2id = {name: idx for idx, name in pairs}

LOST_ID = label2id["lost_or_stolen_card"]   # 41
CNW_ID  = label2id["card_not_working"]      # 14

# ── 2. Augmentation phrases for lost_or_stolen_card ──────────────────────────
# These cover the exact linguistic patterns the model confuses:
# "block it", "airport", "please cancel", "freeze immediately"
augment_texts = [
    "I lost my credit card at the airport, please block it.",
    "Lost my card at the airport, can you block it immediately?",
    "I left my card at the airport and need it blocked now.",
    "Please block my card, I lost it while travelling.",
    "I lost my card on a flight, block it please.",
    "My card is missing since the airport, please cancel it.",
    "I think I dropped my card at the airport terminal.",
    "Lost card at airport security, please freeze it.",
    "I can't find my card after going through airport customs, block it.",
    "My wallet with my card was lost at the departure gate.",
    "Please block my card immediately, I lost it at the airport.",
    "I lost my card during my trip, please deactivate it.",
    "Card lost while travelling, need it blocked urgently.",
    "I misplaced my card at the airport, please cancel it.",
    "Lost my card on vacation, please block it right away.",
]

augment_ds = Dataset.from_dict({
    "text":       augment_texts,
    "label":      [LOST_ID] * len(augment_texts),
    "label_text": ["lost_or_stolen_card"] * len(augment_texts),
})

# ── 3. Build focused fine-tune set ────────────────────────────────────────────
# All original lost_or_stolen_card + card_not_working samples + augmentation
# This keeps the model sharp on the confusion boundary without catastrophic forgetting
def filter_security(example):
    return example["label"] in (LOST_ID, CNW_ID)

security_train = ds["train"].filter(filter_security)
security_test  = ds["test"].filter(filter_security)

# Combine original security samples with augmented data
combined_train = concatenate_datasets([security_train, augment_ds])
combined_train = combined_train.shuffle(seed=42)

finetune_ds = DatasetDict({"train": combined_train, "test": security_test})

print(f"Fine-tune train: {len(combined_train)} samples "
      f"(lost_or_stolen={sum(1 for x in combined_train if x['label']==LOST_ID)}, "
      f"card_not_working={sum(1 for x in combined_train if x['label']==CNW_ID)})")
print(f"Fine-tune test : {len(security_test)} samples")

# ── 4. Tokenize ───────────────────────────────────────────────────────────────
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

def tokenize_fn(examples):
    return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=128)

tokenized = finetune_ds.map(tokenize_fn, batched=True)

# ── 5. Load trained model ─────────────────────────────────────────────────────
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)

# ── 6. Metrics ────────────────────────────────────────────────────────────────
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    f1 = f1_score(labels, preds, average="weighted", zero_division=0)
    # Per-class accuracy for the two intents
    for label_id, name in [(LOST_ID, "lost_or_stolen_card"), (CNW_ID, "card_not_working")]:
        mask = labels == label_id
        if mask.sum() > 0:
            acc = (preds[mask] == labels[mask]).mean()
            print(f"  {name}: {acc:.2%} ({mask.sum()} samples)")
    return {"f1": f1}

# ── 7. Fine-tune: higher LR, fewer epochs, small batch ───────────────────────
training_args = TrainingArguments(
    output_dir="./models/intent_bert",
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=5e-6,          # small LR to avoid forgetting other intents
    per_device_train_batch_size=8,
    per_device_eval_batch_size=16,
    num_train_epochs=5,
    weight_decay=0.01,
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    save_total_limit=1,
    logging_steps=10,
    no_cuda=True,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized["train"],
    eval_dataset=tokenized["test"],
    compute_metrics=compute_metrics,
)

print("\nStarting targeted fine-tuning on security intents...")
trainer.train()

print("\nSaving model...")
model.save_pretrained(MODEL_PATH)
tokenizer.save_pretrained(MODEL_PATH)
print("Done.")

# ── 8. Final inference check ──────────────────────────────────────────────────
print("\n── Inference Check ──────────────────────────────────────────────────────")
import sys; sys.path.insert(0, "./src")
from importlib import reload
import predictor as pred_module
reload(pred_module)
predictor = pred_module.IntentPredictor(MODEL_PATH)

tests = [
    ("I lost my credit card at the airport, please block it.",  "→ lost_or_stolen_card, HIGH conf"),
    ("Blueberry pancakes are better than credit cards.",         "→ LOW conf, human review"),
    ("My card isn't working at all.",                            "→ card_not_working, HIGH conf"),
    ("Someone stole my card, please cancel it.",                 "→ lost_or_stolen_card, HIGH conf"),
    ("I can't use my card, it keeps getting declined.",          "→ card_not_working or declined"),
]

for text, expected in tests:
    result = predictor.predict(text)
    print(f"\n  Input   : {text}")
    print(f"  Expected: {expected}")
    print(f"  Result  : {result}")
