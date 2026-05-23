import numpy as np
import joblib
from tensorflow.keras.models import load_model
from mfcc import mfcc_extraction

def normalize_mfcc(data):
    return (data - np.min(data)) / (np.max(data) - np.min(data) + 1e-8)

def predict_new_song(audio_file_path, frames_per_matrix=32):
    
    
    model = load_model('model/fma_cnn_audio.keras')
    encoder = joblib.load('model/fma_label_encoder.pkl')

    try:
        
        raw_mfccs = mfcc_extraction(audio_file_path)
        clean_mfccs = raw_mfccs[:, 1:14] 
        
        song_chunks = []
        for start in range(0, len(clean_mfccs) - frames_per_matrix + 1, frames_per_matrix):
            matrix_block = clean_mfccs[start : start + frames_per_matrix]
            scaled_block = normalize_mfcc(matrix_block)
            song_chunks.append(scaled_block)
            
        X_new = np.array(song_chunks)[..., np.newaxis]
        
    except Exception as e:
        print(f"Error with {e}")
        return

    
    predictions = model.predict(X_new, verbose=0)
    
    average_prediction = np.mean(predictions, axis=0)
    winning_index = np.argmax(average_prediction)
    predicted_genre = encoder.inverse_transform([winning_index])[0]
    confidence = average_prediction[winning_index] * 100

    print("\n Probabilities")
    for i, prob in enumerate(average_prediction):
        genre_name = encoder.inverse_transform([i])[0]
        print(f"{genre_name}: {prob*100:.1f}%")

    print(f"\n🎸 Verdict: {predicted_genre.upper()} (Confidence: {confidence:.1f}%)")

if __name__ == "__main__":
    
    predict_new_song("songs/hungarian.wav")