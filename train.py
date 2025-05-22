import numpy as np
import pickle
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Embedding
from tensorflow.keras.optimizers import AdamW

with open("training_data.pkl", "rb") as f:
    X, y, max_len, label_map = pickle.load(f)

with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

vocab_size = len(tokenizer.word_index) + 1
embedding_dim = 128

model = Sequential([
    Embedding(input_dim=vocab_size, output_dim=embedding_dim, input_length=max_len),
    LSTM(128, return_sequences=True, activation="selu"),
    LSTM(128, activation="selu"),
    Dense(64, activation="selu"),
    Dense(len(label_map), activation="sigmoid")
])

model.compile(loss="sparse_categorical_crossentropy", optimizer=AdamW(), metrics=["accuracy"])
model.fit(X, y, epochs=50, batch_size=8, validation_split=0.2)
model.save("chatbot_model.h5")
