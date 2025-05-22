import json
import pickle
import numpy as np
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Load dataset
with open("data.json", "r") as file:
    data = json.load(file)

patterns = []
labels = []
responses = {}

# Extract patterns and labels
for intent in data["intents"]:
    for pattern in intent["patterns"]:
        patterns.append(pattern)
        labels.append(intent["tag"])
    responses[intent["tag"]] = intent["responses"]

# Tokenize text
tokenizer = Tokenizer()
tokenizer.fit_on_texts(patterns)
word_index = tokenizer.word_index

# Convert text to sequences
sequences = tokenizer.texts_to_sequences(patterns)
max_len = max(len(seq) for seq in sequences)
X = pad_sequences(sequences, maxlen=max_len, padding="post")

# Convert labels to numerical format
label_map = {label: idx for idx, label in enumerate(set(labels))}
y = np.array([label_map[label] for label in labels])

# Save tokenizer
with open("tokenizer.pkl", "wb") as f:
    pickle.dump(tokenizer, f)

# Save training data
with open("training_data.pkl", "wb") as f:
    pickle.dump((X, y, max_len, label_map), f)

print("Preprocessing complete. 'training_data.pkl' and 'tokenizer.pkl' created successfully!")
