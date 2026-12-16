# Music Genre Classification

Classifying music genres from `.wav` clips using hand-built spectral/MFCC features and a Random Forest classifier[cite: 10, 12, 14].

## How It Works

* **Feature extraction (`mfcc.py`, `meanstd.py`, `fourier.py`):** Splits audio into `2048`-sample chunks, normalizes chunk RMS energy, applies a Hanning window, and computes 26 MFCCs (via custom mel filterbanks and DCT) plus the mean and standard deviation of the spectral centroid[cite: 11, 13, 14]. There's also a recursive FFT implementation in `fourier.py`[cite: 11].
* **Dataset creation (`dataprocess.py`):** Loops through genre folders (`songs/musicdata`), aggregates `mfcc_mean` and `mfcc_var` alongside spectral centroid stats, and writes `data/dataset.csv`[cite: 10].
* **Training & evaluation (`learn.py`):** Splits the data (`80/20`), scales features with `StandardScaler`, trains a `RandomForestClassifier` (100 trees), prints accuracy and a classification report, and saves the model, scaler, and label encoder under `model/`[cite: 12].
* **Single-song inference (`songcheck.py`):** Loads the saved pipeline and prints the predicted genre and probability breakdown for a `.wav` file[cite: 17].

## Usage

1. Put genre folders inside `songs/musicdata` and run `python dataprocess.py` to generate `data/dataset.csv`[cite: 10].
2. Run `python learn.py` to train and save the model artifacts[cite: 12].
3. Set `SONG_PATH` in `songcheck.py` and run `python songcheck.py` to test a track[cite: 17].

## Tech Stack

Python, NumPy, SciPy, scikit-learn, pandas, librosa, matplotlib, joblib[cite: 10, 12, 13, 14, 17]
