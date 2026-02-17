from flask import Flask, render_template, request, jsonify
import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split

app = Flask(__name__)

model = None
vectorizer = None

def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = ''.join([char if char.isalnum() or char.isspace() else ' ' for char in text])
    text = ' '.join(text.split())
    return text

def train_and_save_model():
    print("Loading dataset...")
    df = pd.read_csv("train-balanced-sarcasm.csv")
    df = df.dropna(subset=['comment', 'label'])

    # ── Use only 30% of data to keep it light and fast ──────────────────────
    df = df.sample(frac=0.3, random_state=42).reset_index(drop=True)
    print(f"Using {len(df)} samples for training")

    df['clean_text'] = df['comment'].apply(clean_text)
    df = df[df['clean_text'].str.len() > 0]

    X = df['clean_text']
    y = df['label']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # ── Lighter TF-IDF: fewer features, no bigrams ───────────────────────────
    global vectorizer
    vectorizer = TfidfVectorizer(
        max_features=2000,   # Reduced from 5000
        min_df=3,            # Ignore very rare words
        max_df=0.9,          # Ignore very common words
        ngram_range=(1, 1)   # Unigrams only (no bigrams)
    )
    X_train_vec = vectorizer.fit_transform(X_train)

    # ── Train simple Naive Bayes (no grid search to save time) ───────────────
    global model
    model = MultinomialNB(alpha=0.5)
    model.fit(X_train_vec, y_train)

    # ── Save model ───────────────────────────────────────────────────────────
    with open('sarcasm_model.pkl', 'wb') as f:
        pickle.dump(model, f)
    with open('vectorizer.pkl', 'wb') as f:
        pickle.dump(vectorizer, f)

    print("✅ Model trained and saved successfully!")

def load_model():
    global model, vectorizer
    try:
        with open('sarcasm_model.pkl', 'rb') as f:
            model = pickle.load(f)
        with open('vectorizer.pkl', 'rb') as f:
            vectorizer = pickle.load(f)
        print("✅ Model loaded successfully!")
    except FileNotFoundError:
        print("No saved model found. Training new model...")
        train_and_save_model()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        text = data.get('text', '')

        if not text or not text.strip():
            return jsonify({'error': 'Please enter some text'}), 400

        cleaned_text = clean_text(text)
        text_vec = vectorizer.transform([cleaned_text])

        prediction = model.predict(text_vec)[0]
        probabilities = model.predict_proba(text_vec)[0]
        confidence = probabilities[prediction] * 100

        return jsonify({
            'text': text,
            'prediction': 'Sarcastic' if prediction == 1 else 'Not Sarcastic',
            'is_sarcastic': bool(prediction == 1),
            'confidence': round(confidence, 2),
            'probabilities': {
                'not_sarcastic': round(probabilities[0] * 100, 2),
                'sarcastic': round(probabilities[1] * 100, 2)
            }
        })

    except Exception as e:
        return jsonify({'error': f'An error occurred: {str(e)}'}), 500

if __name__ == '__main__':
    load_model()
    print("\n" + "="*50)
    print("🚀 Sarcasm Detection Web App is running!")
    print("📱 Open your browser and go to: http://127.0.0.1:5000")
    print("="*50 + "\n")
    app.run(debug=True, port=5000)
