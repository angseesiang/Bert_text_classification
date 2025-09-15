
import tensorflow as tf
from data_collector import TextCleaner, Tokenizer, Vectorizer, make_tf_datasets
from model_builder import ModelBuilder, load_model

def test_text_classification():
    # Sample data
    sample_texts = [
        "This is a positive review.",
        "This is a negative review."
    ]
    sample_labels = [1, 0]

    # Clean
    cleaner = TextCleaner()
    cleaned = [cleaner.clean_text(t) for t in sample_texts]

    # Tokenize
    tok = Tokenizer(model_name='bert-base-uncased', max_length=128)
    tokenized = [tok.tokenize(t) for t in cleaned]

    # Vectorize
    vec = Vectorizer()
    pairs = [vec.vectorize(tk) for tk in tokenized]
    input_ids, attention_masks = list(zip(*pairs))  # lists of token id lists & mask lists

    # Build a padded tf.data.Dataset
    ds = make_tf_datasets(list(input_ids), list(attention_masks), sample_labels, pad_to=128)

    # Load a saved model (expects a classifier at model/bert_text_classifier)
    model = load_model()

    # Evaluate (auto-compiles if needed)
    mb = ModelBuilder()
    acc = mb.evaluate_model(model, ds)
    print(f"Test Model Accuracy: {acc:.4f}")

if __name__ == "__main__":
    test_text_classification()
