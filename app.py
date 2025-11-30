
from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import pandas as pd
import os
import difflib
import google.generativeai as genai


# Initialize Flask app
app = Flask(__name__)
CORS(app)

# Home route for root URL
@app.route('/')
def home():
    return "Heart Disease Prediction API is running."

# Get the absolute path to the model file
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'heart_disease_model.pkl')

with open(MODEL_PATH, 'rb') as model_file:
    clf_heart_disease = pickle.load(model_file)

with open(os.path.join(BASE_DIR, 'probability_model.pkl'), 'rb') as prob_file:
    clf_probability = pickle.load(prob_file)

with open(os.path.join(BASE_DIR, 'vectorizer.pkl'), 'rb') as vec_file:
    vectorizer = pickle.load(vec_file)


# Load dataset
df = pd.read_csv(os.path.join(BASE_DIR, 'heart_disease_text_dataset.csv'))

# === GEMINI SETUP ===
GOOGLE_API_KEY = "AIzaSyATY_pSgJnnSe4zlryZ1WnLC4j8ujmDzsQ"  # Add your Gemini API key here
genai.configure(api_key=GOOGLE_API_KEY)
gemini_model = genai.GenerativeModel('gemini-1.5-pro')

# === Helper Functions ===
def preprocess_symptoms(text):
    return ' '.join(text.lower().strip().split())

def get_closest_match(symptom, options):
    matches = difflib.get_close_matches(symptom, options, n=1, cutoff=0.85)
    return matches[0] if matches else None

def get_gemini_recommendation(symptoms, heart_disease, probability):
    prompt = f"""
    A patient has the following symptoms: {symptoms}.
    Based on the AI prediction, the result is: {heart_disease}, with a probability of {probability}%.
    
    Please provide:
    1. A brief summary in layman terms.
    2. Suggested lifestyle recommendations.
    3. Diet and exercise tips.
    4. Whether the user should consult a doctor.
    
    Keep it clear and easy to understand.
    """
    response = gemini_model.generate_content(prompt)
    return response.text.strip()

# === API Route ===
@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        symptoms = data.get('symptoms', '').strip()

        if not symptoms:
            return jsonify({'error': 'No symptoms provided'}), 400

        normalized_symptoms = preprocess_symptoms(symptoms)
        symptoms_vect = vectorizer.transform([normalized_symptoms])

        # Predict Heart Disease
        heart_disease_pred = clf_heart_disease.predict(symptoms_vect)
        heart_disease = 'Heart Disease' if heart_disease_pred[0] == 1 else 'No Heart Disease'

        # Search for exact or closest match in dataset
        df['Normalized Symptoms'] = df['Symptoms'].apply(preprocess_symptoms)
        exact_match = df[df['Normalized Symptoms'] == normalized_symptoms]

        if not exact_match.empty:
            probability = exact_match['Probability'].values[0]
        else:
            closest = get_closest_match(normalized_symptoms, df['Normalized Symptoms'].tolist())
            if closest:
                probability = df[df['Normalized Symptoms'] == closest]['Probability'].values[0]
            else:
                # If no match at all, predict using the model
                probability_pred = clf_probability.predict(symptoms_vect)
                probability = round(float(probability_pred[0]) * 100, 2)

        # Get Gemini Recommendation
        recommendation = get_gemini_recommendation(symptoms, heart_disease, probability)

        return jsonify({
            'heart_disease': heart_disease,
            'probability': f"{probability}%",
            'recommendation': recommendation
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)
