import json
import numpy as np
import pickle
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Load dataset
with open("data.json", "r") as file:
    data = json.load(file)
print(data)  # Check if data loads correctly

# Data preprocessing
patterns = []
labels = []
responses = {}

for intent in data["intents"]:
    for pattern in intent["patterns"]:
        patterns.append(pattern)
        labels.append(intent["tag"])
    responses[intent["tag"]] = intent["responses"]

# Tokenization
tokenizer = Tokenizer()
tokenizer.fit_on_texts(patterns)
word_index = tokenizer.word_index

sequences = tokenizer.texts_to_sequences(patterns)
max_len = max(len(seq) for seq in sequences)
X = pad_sequences(sequences, maxlen=max_len, padding="post")

# Convert labels to numerical values
label_map = {label: idx for idx, label in enumerate(set(labels))}
y = np.array([label_map[label] for label in labels])

# Save tokenizer
with open("tokenizer.pkl", "wb") as f:
    pickle.dump(tokenizer, f)
