import tensorflow as tf
from sklearn.model_selection import train_test_split

# Import classes from other modules
from data_collector import DataCollector, TextCleaner, Tokenizer, Vectorizer
from model_builder import ModelBuilder, train_model, save_model, load_model

# Data collection
data_collector = DataCollector()
texts, labels = data_collector.collect_data('your_data_source')

# Text cleaning
text_cleaner = TextCleaner()
cleaned_texts = [text_cleaner.clean_text(text) for text in texts]

# Tokenization
tokenizer = Tokenizer()
tokenized_texts = [tokenizer.tokenize(text) for text in cleaned_texts]

# Vectorization
vectorizer = Vectorizer()
input_ids, attention_masks = zip(*[vectorizer.vectorize(tokens) for tokens in tokenized_texts])

# Splitting data
train_ids, test_ids, train_masks, test_masks, train_labels, test_labels = train_test_split(
    input_ids, attention_masks, labels
)

# Converting to TensorFlow datasets
train_data = tf.data.Dataset.from_tensor_slices(
    (dict(input_ids=train_ids, attention_mask=train_masks), train_labels)
)
test_data = tf.data.Dataset.from_tensor_slices(
    (dict(input_ids=test_ids, attention_mask=test_masks), test_labels)
)

# Model building
model_builder = ModelBuilder()
model = model_builder.build_model(num_labels=2)

# Training the model
train_model(model, train_data, train_labels, epochs=3)

# Evaluating the model
accuracy = model_builder.evaluate_model(model, test_data, test_labels)
print(f"Model Accuracy: {accuracy}")

# Saving the model
save_model(model)

