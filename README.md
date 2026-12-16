# Music Genre Classification

Classifying music genres from `.wav` clips using hand-built spectral/MFCC features and a Random Forest classifier.

## How It Works

* **Feature extraction (`mfcc.py`, `meanstd.py`, `fourier.py`):** Splits audio into `2048`-sample chunks, normalizes chunk RMS energy, applies a Hanning window, and computes 26 MFCCs (via custom mel filterbanks and DCT) plus the mean and standard deviation of the spectral centroid. There's also a recursive FFT implementation in `fourier.py`.
* **Dataset creation (`dataprocess.py`):** Loops through genre folders (`songs/musicdata`), aggregates `mfcc_mean` and `mfcc_var` alongside spectral centroid stats, and writes `data/dataset.csv`.
* **Training & evaluation (`learn.py`):** Splits the data (`80/20`), scales features with `StandardScaler`, trains a `RandomForestClassifier` (100 trees), prints accuracy and a classification report, and saves the model, scaler, and label encoder under `model/`.
* **Single-song inference (`songcheck.py`):** Loads the saved pipeline and prints the predicted genre and probability breakdown for a `.wav` file.

## Usage

1. Put genre folders inside `songs/musicdata` and run `python dataprocess.py` to generate `data/dataset.csv`.
2. Run `python learn.py` to train and save the model artifacts.
3. Set `SONG_PATH` in `songcheck.py` and run `python songcheck.py` to test a track.

## Tech Stack

Python, NumPy, SciPy, scikit-learn, pandas, librosa, matplotlib, joblib
