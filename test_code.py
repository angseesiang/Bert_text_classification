def test_text_classification():
    # Sample data
    sample_texts = ["This is a positive review.", "This is a negative review."]
    sample_labels = [1, 0]

    # Data collection
    data_collector = DataCollector()
    texts, labels = data_collector.collect_data('test_source')

    # Text cleaning
    text_cleaner = TextCleaner()
    cleaned_texts = [text_cleaner.clean_text(text) for text in sample_texts]

    # Tokenization
    tokenizer = Tokenizer()
    tokenized_texts = [tokenizer.tokenize(text) for text in cleaned_texts]

    # Vectorization
    vectorizer = Vectorizer()
    input_ids, attention_masks = zip(*[vectorizer.vectorize(tokens) for tokens in tokenized_texts])

    # Convert to TensorFlow dataset
    test_data = tf.data.Dataset.from_tensor_slices((dict(input_ids=input_ids, attention_mask=attention_masks), sample_labels))

    # Model building
    model_builder = ModelBuilder()
    model = model_builder.build_model(num_labels=2)

    # Loading the pre-trained model
    loaded_model = load_model()

    # Evaluating the model
    accuracy = model_builder.evaluate_model(loaded_model, test_data, sample_labels)
    print(f"Test Model Accuracy: {accuracy}")

test_text_classification()

