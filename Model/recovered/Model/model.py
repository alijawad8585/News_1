"""Construct the DeBERTa classifier with persistent class names."""

from transformers import AutoModelForSequenceClassification, AutoTokenizer


def build_model(model_name, label_mapping):
    id2label = {int(index): details["name"] for index, details in label_mapping.items()}
    label2id = {name: index for index, name in id2label.items()}
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=len(id2label), id2label=id2label, label2id=label2id,
    )
    return model, tokenizer
