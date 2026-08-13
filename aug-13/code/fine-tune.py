import pandas as pd
import numpy as np
import torch

from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer
)

from peft import LoraConfig, TaskType, get_peft_model
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report


# ============================================================
# 1. SETTINGS
# ============================================================

FILE = "data/Sentences_50Agree.txt"
MODEL_NAME = "bert-base-uncased"

NUM_LABELS = 3

LABELS = {
    0: "NEGATIVE",
    1: "NEUTRAL",
    2: "POSITIVE"
}


# ============================================================
# 2. LOAD DATA
# ============================================================

rows = []

with open(FILE, encoding="latin-1") as f:

    for line in f:
        text, label = line.strip().rsplit("@", 1)

        rows.append({
            "text": text,
            "label": {
                "negative": 0,
                "neutral": 1,
                "positive": 2
            }[label]
        })

df = pd.DataFrame(rows)

print("\nOriginal dataset:")
print(df["label"].value_counts())


# ============================================================
# 3. CREATE SMALL BALANCED DATASET
# ============================================================

print("\nDemo dataset:")
print(df["label"].value_counts())


# ============================================================
# 4. TRAIN / TEST SPLIT
# ============================================================

train_df, test_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=df["label"]
)

print("\nTraining examples:", len(train_df))
print("Testing examples :", len(test_df))


train_data = Dataset.from_pandas(train_df)
test_data = Dataset.from_pandas(test_df)


# ============================================================
# 5. TOKENIZER
# ============================================================

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


def tokenize(batch):

    return tokenizer(
        batch["text"],
        padding="max_length",
        truncation=True,
        max_length=128
    )


train_data = train_data.map(tokenize, batched=True)
test_data = test_data.map(tokenize, batched=True)


# ============================================================
# 6. LOAD BERT
# ============================================================

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=NUM_LABELS
)


# ============================================================
# 7. ADD LoRA
# ============================================================

lora_config = LoraConfig(
    task_type=TaskType.SEQ_CLS,

    r=8,

    lora_alpha=16,

    lora_dropout=0.1,

    target_modules=["query", "value"]
)

model = get_peft_model(
    model,
    lora_config
)


print("\n" + "=" * 50)
print("LoRA PARAMETERS")
print("=" * 50)

model.print_trainable_parameters()


# ============================================================
# 8. TRAINING
# ============================================================

training_args = TrainingArguments(
    output_dir="./results",

    num_train_epochs=5,

    per_device_train_batch_size=8,

    learning_rate=2e-4,

    logging_steps=20,

    save_strategy="no",

    report_to="none"
)


trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_data
)


print("\n" + "=" * 50)
print("TRAINING")
print("=" * 50)

trainer.train()


# ============================================================
# 9. EVALUATION
# ============================================================

print("\n" + "=" * 50)
print("EVALUATION")
print("=" * 50)

result = trainer.predict(test_data)

predictions = np.argmax(
    result.predictions,
    axis=1
)

actual = test_df["label"].values

accuracy = accuracy_score(
    actual,
    predictions
)

print("\nAccuracy:", accuracy)

print(
    classification_report(
        actual,
        predictions,
        target_names=[
            "Negative",
            "Neutral",
            "Positive"
        ]
    )
)


# ============================================================
# 10. INTERACTIVE PREDICTION
# ============================================================

print("\n" + "=" * 50)
print("TRY YOUR OWN SENTENCE")
print("=" * 50)

model.eval()

while True:

    text = input("\nFinancial sentence (q to quit): ")

    if text.lower() == "q":
        break

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    # Move inputs to same device as model
    device = next(model.parameters()).device
    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():

        outputs = model(**inputs)

    prediction = torch.argmax(
        outputs.logits,
        dim=1
    ).item()

    probabilities = torch.softmax(
        outputs.logits,
        dim=1
    )[0]

    print(
        f"Prediction: {LABELS[prediction]}"
    )

    print(
        f"Confidence: {probabilities[prediction].item():.2%}"
    )