import json
import os
import random
import re
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, Trainer, TrainingArguments

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DATA_PATH = Path("labeled_posts.csv")
OUTPUT_DIR = Path("artifacts")
OUTPUT_DIR.mkdir(exist_ok=True)

LABEL_MAP = {"analysis": 0, "hot_take": 1, "reaction": 2}
ID_TO_LABEL = {v: k for k, v in LABEL_MAP.items()}
MODEL_NAME = "distilbert-base-uncased"


def build_dataset():
    df = pd.read_csv(DATA_PATH)
    df = df[["text", "label"]].copy()
    df = df.dropna(subset=["text", "label"])
    df["label_id"] = df["label"].map(LABEL_MAP)
    df = df.dropna(subset=["label_id"]).reset_index(drop=True)

    train_df, temp_df = train_test_split(df, test_size=0.30, random_state=SEED, stratify=df["label_id"])
    val_df, test_df = train_test_split(temp_df, test_size=0.50, random_state=SEED, stratify=temp_df["label_id"])

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)
    return train_df, val_df, test_df


def tokenize_examples(examples, tokenizer):
    return tokenizer(examples["text"], truncation=True, max_length=256)


def make_hf_dataset(df, tokenizer):
    ds = Dataset.from_pandas(df[["text", "label_id"]].rename(columns={"label_id": "labels"}))
    return ds.map(lambda ex: tokenize_examples(ex, tokenizer), batched=True)


def build_baseline_predictions(df, use_groq=False):
    if use_groq:
        from groq import Groq
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY not set")
        client = Groq(api_key=api_key)
        system_prompt = """
You are classifying basketball fan posts into one of three labels: analysis, hot_take, or reaction.

analysis: a post that makes a structured, evidence-based observation about tactics, stats, schemes, or matchups.
hot_take: a bold, declarative opinion that does not rely on much supporting evidence.
reaction: an immediate emotional response to a moment, play, or result.

Respond with only the label name.
"""
        preds = []
        for text in df["text"].tolist():
            response = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"Classify this post:\n\n{text}"},
                ],
                temperature=0,
                max_tokens=20,
            )
            raw = response.choices[0].message.content.strip().lower()
            for label in sorted(LABEL_MAP, key=len, reverse=True):
                if raw == label or label in raw:
                    preds.append(label)
                    break
            else:
                preds.append(None)
            time.sleep(0.1)
        return preds

    preds = []
    for text in df["text"].tolist():
        lowered = text.lower()
        if any(word in lowered for word in ["because", "spacing", "scheme", "rotation", "defense", "offense", "stats", "lineup", "turnover", "matchup", "rebounding", "shot profile", "paint", "rim", "screen"]):
            preds.append("analysis")
        elif any(word in lowered for word in ["trash", "worst", "overrated", "clueless", "washed", "fraud", "should be fired", "never", "embarrassing", "stupid", "disaster", "idiot", "fake"]):
            preds.append("hot_take")
        else:
            preds.append("reaction")
    return preds


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return {"accuracy": accuracy_score(labels, predictions)}


def main():
    train_df, val_df, test_df = build_dataset()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    train_dataset = make_hf_dataset(train_df, tokenizer)
    val_dataset = make_hf_dataset(val_df, tokenizer)
    test_dataset = make_hf_dataset(test_df, tokenizer)

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(LABEL_MAP),
        id2label=ID_TO_LABEL,
        label2id=LABEL_MAP,
    )

    training_args = TrainingArguments(
        output_dir=str(OUTPUT_DIR / "takemeter-model"),
        num_train_epochs=3,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=16,
        learning_rate=2e-5,
        weight_decay=0.01,
        warmup_steps=20,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        logging_steps=10,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )
    trainer.train()

    test_output = trainer.predict(test_dataset)
    pred_ids = np.argmax(test_output.predictions, axis=-1)
    true_ids = test_output.label_ids
    probs = torch.nn.functional.softmax(torch.tensor(test_output.predictions), dim=-1).numpy()

    ft_accuracy = accuracy_score(true_ids, pred_ids)
    label_names = [ID_TO_LABEL[i] for i in range(len(LABEL_MAP))]
    report = classification_report(true_ids, pred_ids, target_names=label_names, output_dict=True, zero_division=0)
    cm = confusion_matrix(true_ids, pred_ids)

    fig, ax = plt.subplots(figsize=(6, 4))
    ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=label_names).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Fine-Tuned DistilBERT Confusion Matrix")
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    try:
        baseline_preds = build_baseline_predictions(test_df, use_groq=True)
        baseline_source = "groq"
    except Exception as exc:
        print(f"Groq baseline unavailable: {exc}")
        baseline_preds = build_baseline_predictions(test_df, use_groq=False)
        baseline_source = "heuristic-fallback"

    baseline_valid = []
    for pred, true_id in zip(baseline_preds, true_ids):
        if pred is None:
            continue
        baseline_valid.append((LABEL_MAP[pred], true_id))

    if baseline_valid:
        bl_pred_ids = [p for p, _ in baseline_valid]
        bl_true_ids = [t for _, t in baseline_valid]
        bl_accuracy = accuracy_score(bl_true_ids, bl_pred_ids)
    else:
        bl_accuracy = 0.0
        bl_pred_ids = []
        bl_true_ids = []

    results = {
        "baseline_source": baseline_source,
        "baseline_accuracy": round(float(bl_accuracy), 4),
        "finetuned_accuracy": round(float(ft_accuracy), 4),
        "improvement": round(float(ft_accuracy - bl_accuracy), 4),
        "label_map": LABEL_MAP,
        "model": MODEL_NAME,
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
        "test_set_size": int(len(test_df)),
    }

    with (OUTPUT_DIR / "evaluation_results.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    wrong_idx = np.where(pred_ids != true_ids)[0]
    error_examples = []
    for idx in wrong_idx[:6]:
        text = test_df.iloc[idx]["text"]
        true_label = ID_TO_LABEL[true_ids[idx]]
        pred_label = ID_TO_LABEL[pred_ids[idx]]
        confidence = float(probs[idx][pred_ids[idx]])
        error_examples.append({
            "text": text,
            "true_label": true_label,
            "predicted_label": pred_label,
            "confidence": round(confidence, 3),
        })

    with (OUTPUT_DIR / "error_examples.json").open("w", encoding="utf-8") as f:
        json.dump(error_examples, f, indent=2)

    print("Fine-tuned accuracy:", round(ft_accuracy, 4))
    print("Baseline accuracy:", round(bl_accuracy, 4))
    print("Saved artifacts to", OUTPUT_DIR)


if __name__ == "__main__":
    main()
