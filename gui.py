import tkinter as tk
from tkinter import messagebox

# Import your model and necessary functions
import pickle
import joblib

# Load the model and vectorizer (adjust file names as needed)..
model = joblib.load('sentiment_model.pkl')
vectorizer = joblib.load('vectorizer.pkl')

# Clean text function.
def clean_text(text):
    # You already have this logic in your code — put actual clean logic here
    import re
    from nltk.corpus import stopwords
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = ' '.join(word for word in text.split() if word not in stopwords.words('english'))
    return text

# Prediction function
def predict_sentiment(text):
    cleaned = clean_text(text)
    vector = vectorizer.transform([cleaned]).toarray()
    pred = model.predict(vector)[0]
    sentiment_map = {0: 'Negative', 1: 'Neutral', 2: 'Positive'}
    return sentiment_map.get(pred, "Unknown")

# ------------------ GUI Starts Here ------------------

# Create main window
root = tk.Tk()
root.title("Sentiment Analyzer")
root.geometry("400x300")
root.configure(bg="#f0f0f0")

# Heading
heading = tk.Label(root, text="Enter Your Review", font=("Arial", 14), bg="#f0f0f0")
heading.pack(pady=10)

# Text input
text_input = tk.Text(root, height=5, width=40, font=("Arial", 12))
text_input.pack()

# Output label
output_label = tk.Label(root, text="", font=("Arial", 14), fg="blue", bg="#f0f0f0")
output_label.pack(pady=20)

# Predict button callback
def on_predict():
    user_text = text_input.get("1.0", tk.END).strip()
    if not user_text:
        messagebox.showwarning("Warning", "Please enter some text!")
        return
    result = predict_sentiment(user_text)
    output_label.config(text=f"Sentiment: {result}")

# Predict button
predict_btn = tk.Button(root, text="Predict", command=on_predict, font=("Arial", 12), bg="lightblue")
predict_btn.pack()

# Start GUI loop
root.mainloop()


