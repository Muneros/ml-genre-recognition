import os
import numpy as np
import librosa
import joblib
from mfcc import mfcc_extraction
from meanstd import meanstd

def predict_genre(file_path, model_path="model/rf_model.pkl", scaler_path="model/scaler.pkl", le_path="model/label_encoder.pkl"):
    if not os.path.exists(file_path):
        print(f"Error: File not found at {file_path}")
        return

    clf = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    le = joblib.load(le_path)

    data, sr = librosa.load(file_path, sr=22050)
    
    mfcc_matrix = mfcc_extraction(data, sr)
    stats = meanstd(file_path)

    mfcc_mean = np.mean(mfcc_matrix, axis=0)
    mfcc_var = np.var(mfcc_matrix, axis=0)

    row = list(mfcc_mean) + list(mfcc_var) + list(stats)
    
    X_new = np.array([row])
    X_new_scaled = scaler.transform(X_new)

    prediction = clf.predict(X_new_scaled)
    final_genre = le.inverse_transform(prediction)[0]
    
    probabilities = clf.predict_proba(X_new_scaled)[0]

    print(f"\n--- Song Analysis: {os.path.basename(file_path)} ---")
    print(f"Predicted Genre: {final_genre.upper()}")
    print("\nGenre Probability Breakdown:")
    
    genre_probabilities = []
    for idx, prob in enumerate(probabilities):
        genre_name = le.inverse_transform([idx])[0]
        genre_probabilities.append((genre_name, prob))
        
    genre_probabilities.sort(key=lambda x: x[1], reverse=True)
    
    for genre, prob in genre_probabilities:
        print(f"- {genre}: {prob * 100:.2f}%")

if __name__ == "__main__":
    SONG_PATH = "songs/Ecstasy.wav" 
    predict_genre(SONG_PATH)