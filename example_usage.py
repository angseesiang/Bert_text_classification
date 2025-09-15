# example_usage.py
import warnings
warnings.filterwarnings("ignore")

import tensorflow as tf
from sklearn.model_selection import train_test_split

from data_collector import DataCollector, TextCleaner, Tokenizer, Vectorizer, make_tf_datasets
from model_builder import ModelBuilder, train_model, save_model

# 1) Data collection
data_collector = DataCollector()
texts, labels = data_collector.collect_data(data_source=None)  # set to a CSV path with columns text,label

# 2) Text cleaning
text_cleaner = TextCleaner()
cleaned_texts = [text_cleaner.clean_text(t) for t in texts]

# 3) Tokenization
tok = Tokenizer(model_name='bert-base-uncased', max_length=128)
tokenized = [tok.tokenize(t) for t in cleaned_texts]

# 4) Vectorization
vec = Vectorizer()
pairs = [vec.vectorize(tk) for tk in tokenized]
input_ids, attention_masks = list(zip(*pairs))  # -> List[List[int]], List[List[int]]

# 5) Train/test split
train_ids, test_ids, train_masks, test_masks, y_train, y_test = train_test_split(
    list(input_ids),
    list(attention_masks),
    labels,
    test_size=0.3,
    random_state=42
)

# 6) Build tf.data.Datasets
train_ds = make_tf_datasets(train_ids, train_masks, y_train, pad_to=128)
test_ds  = make_tf_datasets(test_ids,  test_masks,  y_test,  pad_to=128)

# 7) Build model
model_builder = ModelBuilder()
model = model_builder.build_model(num_labels=2)

# 8) Train model
train_model(model, train_ds, epochs=3, batch_size=32, learning_rate=5e-5)

# 9) Evaluate model
test_ds_batched = test_ds.batch(32)
loss, acc = model.evaluate(test_ds_batched, verbose=0)
print(f"Model Accuracy: {acc:.4f}")

# 10) Save model
save_model(model, path='model/bert_text_classifier')
print("Model saved to: model/bert_text_classifier")

