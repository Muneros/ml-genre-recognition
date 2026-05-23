import os
import numpy as np
import pandas as pd
from mfcc import mfcc_extraction

def normalize_mfcc(data):
    return (data - np.min(data)) / (np.max(data) - np.min(data) + 1e-8)

def create_fma_dataset(fma_audio_path="songs/fma_small", fma_metadata_path="songs/fma_metadata/tracks.csv", frames_per_matrix=32):
    
    
    
    tracks = pd.read_csv(fma_metadata_path, index_col=0, header=[0, 1])
    genre_map = tracks['track']['genre_top']
    
    X_data = []
    y_labels = []
    processed_files = 0
    
    
    
    
    for root, dirs, files in os.walk(fma_audio_path):
        for file in files:
            if file.endswith('.mp3'):
                try:
                    
                    track_id = int(file.replace('.mp3', ''))
                    genre = genre_map.loc[track_id]
                    
                    
                    if pd.isna(genre): continue
                        
                    file_path = os.path.join(root, file)
                    
                    
                    raw_mfccs = mfcc_extraction(file_path)
                    clean_mfccs = raw_mfccs[:, 1:14] 
                    
                    
                    for start in range(0, len(clean_mfccs) - frames_per_matrix + 1, frames_per_matrix):
                        matrix_block = clean_mfccs[start : start + frames_per_matrix]
                        scaled_block = normalize_mfcc(matrix_block)
                        
                        X_data.append(scaled_block)
                        y_labels.append(genre)
                        
                    processed_files += 1
                    if processed_files % 100 == 0:
                        print(f"Processed {processed_files} files ")
                        
                except Exception as e:
                    
                    pass

    X = np.array(X_data)
    y = np.array(y_labels)
    
    np.save("fma_X_matrices.npy", X)
    np.save("fma_y_labels.npy", y)
    
    print(f"success")

if __name__ == "__main__":
    create_fma_dataset()