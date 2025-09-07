from transformers import TFBertForSequenceClassification, BertConfig

class ModelBuilder:
    def build_model(self, num_labels: int):
        config = BertConfig.from_pretrained('bert-base-uncased', num_labels=num_labels)
        model = TFBertForSequenceClassification.from_pretrained('bert-base-uncased', config=config)
        return model

    def evaluate_model(self, model, test_data, test_labels):
        loss, accuracy = model.evaluate(test_data, test_labels)
        return accuracy

# Fine-tuning the model
def train_model(model, train_data, train_labels, epochs=3, batch_size=32):
    optimizer = tf.keras.optimizers.Adam(learning_rate=5e-5)
    model.compile(optimizer=optimizer, loss=model.compute_loss, metrics=['accuracy'])
    model.fit(train_data, train_labels, epochs=epochs, batch_size=batch_size)

# Saving the model
def save_model(model, path='model/bert_text_classifier'):
    model.save_pretrained(path)

# Load the model
def load_model(path='model/bert_text_classifier'):
    return TFBertForSequenceClassification.from_pretrained(path)

