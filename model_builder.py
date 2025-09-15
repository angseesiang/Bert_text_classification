
import tensorflow as tf
from transformers import TFBertForSequenceClassification, BertConfig

class ModelBuilder:
    def build_model(self, num_labels: int):
        config = BertConfig.from_pretrained('bert-base-uncased', num_labels=num_labels)
        model = TFBertForSequenceClassification.from_pretrained(
            'bert-base-uncased',
            config=config,
            from_pt=True,          # or set to False if you installed TF weights
            use_safetensors=False
        )
        return model

    def evaluate_model(self, model, test_ds):
        # Ensure the model is compiled before evaluation
        if not getattr(model, "_is_compiled", False):
            optimizer = tf.keras.optimizers.Adam(learning_rate=5e-5)
            loss = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
            model.compile(optimizer=optimizer, loss=loss, metrics=['accuracy'])

        # Batch if needed
        if hasattr(test_ds, "batch"):
            test_ds = test_ds.batch(32)

        loss, acc = model.evaluate(test_ds, verbose=0)
        return float(acc)

def train_model(model, train_ds, epochs: int = 3, batch_size: int = 32, learning_rate: float = 5e-5):
    """
    Train with explicit loss so labels come from the dataset's y.
    train_ds must yield (features_dict, labels) where labels are int class IDs.
    """
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    loss = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
    model.compile(optimizer=optimizer, loss=loss, metrics=['accuracy'])

    if hasattr(train_ds, "batch"):
        train_ds = train_ds.batch(batch_size)

    model.fit(train_ds, epochs=epochs, verbose=1)

def save_model(model, path: str = 'model/bert_text_classifier'):
    model.save_pretrained(path)

def load_model(path: str = 'model/bert_text_classifier'):
    return TFBertForSequenceClassification.from_pretrained(path)
