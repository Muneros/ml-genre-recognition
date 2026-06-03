import os
import numpy as np
import pandas as pd
import librosa
from mfcc import mfcc_extraction
from meanstd import meanstd

def process_smart_dataset(root_dir, output_csv="data/dataset.csv"):
    all_data = []
    
    print("Processing data")
    for genre in os.listdir(root_dir):
        genre_path = os.path.join(root_dir, genre)
        if os.path.isdir(genre_path):
            print(f"-> Analysis: {genre}")
            for file in os.listdir(genre_path):
                if file.endswith('.wav'):
                    file_path = os.path.join(genre_path, file)
                    try:
                        data, sr = librosa.load(file_path, sr=22050)
                        
                        
                        mfcc_matrix = mfcc_extraction(data, sr)
                        
                       
                        mfcc_mean = np.mean(mfcc_matrix, axis=0) # 26 numbers
                        mfcc_var = np.var(mfcc_matrix, axis=0)   # 26 numbers
                        
                        
                        stats = meanstd(file_path)
                        
                        
                        row = list(mfcc_mean) + list(mfcc_var) + list(stats) + [genre]
                        all_data.append(row)
                        
                    except Exception as e:
                        print(f"Error - {file}: {e}")
    
    if not all_data:
        return

    
    num_mfcc = len(mfcc_mean)
    num_stats = len(stats)
    
    columns = [f"mfcc_mean_{i}" for i in range(num_mfcc)] + \
              [f"mfcc_var_{i}" for i in range(num_mfcc)] + \
              [f"stat_{i}" for i in range(num_stats)] + \
              ["label"]
    
    df = pd.DataFrame(all_data, columns=columns)
    df.to_csv(output_csv, index=False)
    print(f"{output_csv}. Shape: {df.shape} ")

if __name__ == "__main__":
    process_smart_dataset("songs/musicdata")