import json
import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Load required files
with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

with open("training_data.pkl", "rb") as f:
    _, _, max_len, label_map = pickle.load(f)

with open("data.json", "r") as file:
    data = json.load(file)

# Load trained model
model = tf.keras.models.load_model("chatbot_model.h5")

# Preprocess user input
def preprocess_text(text):
    seq = tokenizer.texts_to_sequences([text])
    padded_seq = pad_sequences(seq, maxlen=max_len, padding="post")
    return padded_seq

# Predict intent
def predict_intent(text):
    processed_text = preprocess_text(text)
    prediction = model.predict(processed_text)
    predicted_label = np.argmax(prediction)
    
    # Map predicted label to intent
    for intent, index in label_map.items():
        if index == predicted_label:
            return intent
    return "unknown"

# Get response from data.json
def get_response(intent):
    for item in data["intents"]:
        if item["tag"] == intent:
            return np.random.choice(item["responses"])  # Random response from the list
    return "Sorry, I don't understand."

# Chat interface
def chat():
    print("Chatbot is ready! Type 'exit' to stop.")
    while True:
        user_input = input("You: ")
        if user_input.lower() == "exit":
            print("Chatbot: Goodbye!")
            break
        
        intent = predict_intent(user_input)
        response = get_response(intent)
        print(f"Chatbot: {response}")

# Run chatbot
chat()
