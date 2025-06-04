from flask import Flask, request, jsonify,render_template
from flask_cors import CORS
import json
import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences

app = Flask(__name__)
CORS(app)  # Allow frontend to access backend

@app.route("/")
def home():
    return render_template("index.html")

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

# API endpoint for chatbot
@app.route("/chat", methods=["POST"])
def chat():
    data = request.json
    user_input = data.get("message", "")

    intent = predict_intent(user_input)
    response = get_response(intent)

    return jsonify({"response": response})

if __name__ == "__main__":
    app.run(debug=True)
