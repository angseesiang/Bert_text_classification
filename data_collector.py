# data_collector.py
from dataclasses import dataclass
from typing import List, Tuple, Iterable, Dict, Any, Optional
import os
import pandas as pd
import tensorflow as tf
from transformers import BertTokenizerFast

@dataclass
class DataCollector:
    """
    Loads texts and labels from a CSV (columns: 'text', 'label') if a path is provided and exists.
    Otherwise, returns a tiny toy dataset so the pipeline can run end-to-end.
    """
    def collect_data(self, data_source: Optional[str] = None) -> Tuple[List[str], List[int]]:
        if data_source and os.path.exists(data_source):
            df = pd.read_csv(data_source)
            texts = df['text'].astype(str).tolist()
            labels = df['label'].astype(int).tolist()
            return texts, labels

        # Fallback toy dataset (binary sentiment-ish)
        texts = [
            "I love this movie, it was fantastic!",
            "Absolutely terrible experience; would not recommend.",
            "Great performance and solid story.",
            "The product broke after one day. Very disappointed."
        ]
        labels = [1, 0, 1, 0]
        return texts, labels

class TextCleaner:
    """
    Very light cleaner—customize as needed. Kept minimal to avoid changing user text.
    """
    def clean_text(self, text: str) -> str:
        return text.strip()

class Tokenizer:
    """
    Uses Hugging Face BertTokenizerFast for subword tokenization.
    """
    def __init__(self, model_name: str = 'bert-base-uncased', max_length: int = 128):
        self.tokenizer = BertTokenizerFast.from_pretrained(model_name)
        self.max_length = max_length

    def tokenize(self, text: str) -> Dict[str, Any]:
        return self.tokenizer(
            text,
            truncation=True,
            padding=False,
            max_length=self.max_length,
            return_attention_mask=True,
            return_tensors=None
        )

class Vectorizer:
    """
    Converts tokenization output to (input_ids, attention_mask).
    """
    def vectorize(self, tokenized: Dict[str, Any]) -> Tuple[List[int], List[int]]:
        return tokenized['input_ids'], tokenized['attention_mask']

def make_tf_datasets(
    input_ids: List[List[int]],
    attention_masks: List[List[int]],
    labels: List[int],
    pad_to: int = 128
) -> tf.data.Dataset:
    """
    Pads sequences to 'pad_to' and builds a tf.data.Dataset of ((features), labels).
    """
    def pad(seq: List[int], length: int, pad_val: int = 0) -> List[int]:
        if len(seq) >= length:
            return seq[:length]
        return seq + [pad_val] * (length - len(seq))

    padded_ids = [pad(ids, pad_to, 0) for ids in input_ids]
    padded_masks = [pad(msk, pad_to, 0) for msk in attention_masks]
    features = {
        "input_ids": tf.constant(padded_ids, dtype=tf.int32),
        "attention_mask": tf.constant(padded_masks, dtype=tf.int32)
    }
    labels_tf = tf.constant(labels, dtype=tf.int32)
    ds = tf.data.Dataset.from_tensor_slices((features, labels_tf))
    return ds

