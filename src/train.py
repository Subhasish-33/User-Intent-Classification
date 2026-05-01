import torch
import numpy as np
from collections import Counter
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
from sklearn.metrics import f1_score, precision_score, recall_score

# 1. Load Real Banking77 Dataset (9993 train / 3076 test, 77 intents)
print("Loading Banking77 dataset...")
dataset = load_dataset("mteb/banking77", cache_dir="./data")

# 2. Build id2label / label2id from the actual data
pairs    = sorted(set(zip(dataset["train"]["label"], dataset["train"]["label_text"])))
id2label = {idx: name for idx, name in pairs}
label2id = {name: idx for idx, name in pairs}
print(f"Loaded {len(dataset['train'])} train / {len(dataset['test'])} test samples across {len(id2label)} intents")

# 3. Tokenize
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

def tokenize_fn(examples):
    return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=128)

tokenized = dataset.map(tokenize_fn, batched=True)

# 4. Model with correct label mappings
model = AutoModelForSequenceClassification.from_pretrained(
    "bert-base-uncased",
    num_labels=77,
    id2label=id2label,
    label2id=label2id,
)

# 5. Weighted Cross-Entropy to handle class imbalance
label_counts = Counter(dataset["train"]["label"])
weights = torch.tensor(
    [1.0 / label_counts[i] for i in range(77)], dtype=torch.float32
)
weights = weights / weights.sum() * 77  # normalize so mean weight ≈ 1

class WeightedTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels  = inputs.pop("labels")
        outputs = model(**inputs)
        loss    = torch.nn.functional.cross_entropy(
            outputs.logits, labels, weight=weights.to(outputs.logits.device)
        )
        return (loss, outputs) if return_outputs else loss

# 6. Metrics
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "f1":        f1_score(labels, preds, average="weighted", zero_division=0),
        "precision": precision_score(labels, preds, average="weighted", zero_division=0),
        "recall":    recall_score(labels, preds, average="weighted", zero_division=0),
    }

# 7. Training Arguments
training_args = TrainingArguments(
    output_dir="./models/intent_bert",
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    num_train_epochs=3,
    weight_decay=0.01,
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    save_total_limit=1,
    logging_steps=50,
    no_cuda=True,
)

trainer = WeightedTrainer(
    model=model,
    args=training_args,
    train_dataset=tokenized["train"],
    eval_dataset=tokenized["test"],
    compute_metrics=compute_metrics,
)

# 8. Train and Save
print("Starting training on real Banking77 data...")
trainer.train()

print("Saving model...")
model.save_pretrained("./models/intent_bert")
tokenizer.save_pretrained("./models/intent_bert")
print("Done. Model saved to ./models/intent_bert")
