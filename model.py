import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

# Load dataset
df = pd.read_csv('./heart_disease_text_dataset.csv')

# Convert 'Heart Disease' column to numeric (1 = Heart Disease, 0 = No Heart Disease)
df['Heart Disease'] = df['Heart Disease'].apply(lambda x: 1 if x == "Heart Disease" else 0)

# Convert 'Probability' from percentage to decimal (e.g., "65%" → 0.65)
# Remove non-numeric characters (keep only digits and % symbol)
# Convert 'Probability' from percentage to decimal
df['Probability'] = df['Probability'].str.extract(r'(\d+)%')[0]  # Extract numeric part before '%'
df['Probability'] = pd.to_numeric(df['Probability'], errors='coerce') / 100  # Convert to float

# Fill missing probability values with the mean of existing probabilities
df['Probability'] = df['Probability'].fillna(df['Probability'].mean())
  

# Define features (X) and target variables (y1 = Disease, y2 = Probability)
X = df['Symptoms']  # Symptoms (text)
y1 = df['Heart Disease']  # Classification target (Heart Disease)
y2 = df['Probability']  # Regression target (Probability)

# Train-test split
X_train, X_test, y1_train, y1_test, y2_train, y2_test = train_test_split(X, y1, y2, test_size=0.2, random_state=42)

# Text vectorization (convert text into numbers)
vectorizer = CountVectorizer()
X_train_vect = vectorizer.fit_transform(X_train)
X_test_vect = vectorizer.transform(X_test)

# Train a RandomForest model for Heart Disease classification
clf_heart_disease = RandomForestClassifier(n_estimators=100, random_state=42)
clf_heart_disease.fit(X_train_vect, y1_train)

# Train a RandomForest model for Probability regression
clf_probability = RandomForestRegressor(n_estimators=100, random_state=42)  # Changed to RandomForestRegressor
clf_probability.fit(X_train_vect, y2_train)

# Save models and vectorizer
with open('./heart_disease_model.pkl', 'wb') as model_file:
    pickle.dump(clf_heart_disease, model_file)

with open('./probability_model.pkl', 'wb') as prob_file:
    pickle.dump(clf_probability, prob_file)

with open('./vectorizer.pkl', 'wb') as vec_file:
    pickle.dump(vectorizer, vec_file)

print("✅ Models trained and saved successfully!")
