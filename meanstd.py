import numpy as np
from fourier import FFT
from scipy.io import wavfile
import scipy.fft as scft



def meanstd(song):
    samplerate, data = wavfile.read(song)
    if len(data.shape) > 1:
        data = data.mean(axis=1)

    data = data.astype(np.float32) / 32768.0
    data_table = [] 
    chunk_size = 2048
    i = 1
    centroids=[]
    freqs = FFT(chunk_size, 1/samplerate)[:chunk_size//2] #ONLY POSITIVE VALUES

    while (i + 1) * chunk_size < len(data):
        audio_chunk = data[i * chunk_size : (i + 1) * chunk_size]
        data_table.append(audio_chunk) 
        i += 1

    #spectrogram_data = []

    for chunk in data_table:
        
        window = np.hanning(len(chunk)) 
        
        rms = np.sqrt(np.mean(chunk**2))
        if rms > 0:
            chunk = chunk / rms
            
        fft_values = FFT(chunk * window)
        amplitude = np.abs(fft_values)
        #db_spectrum = 20 * np.log10(amplitude + 1e-9)
        #spectrogram_data.append(db_spectrum[:chunk_size//2])
        
        suma_amplitud = np.sum(amplitude[:chunk_size//2])
        
        
        if suma_amplitud > 0:
            centroid = np.sum(freqs * amplitude[:chunk_size//2]) / suma_amplitud
        else:
            centroid = 0.0
            
        centroids.append(centroid)

    
    mean_centroid = np.mean(centroids)
    std_centroid = np.std(centroids)

    print(f"Średni Środek Ciężkości: {mean_centroid:.2f} Hz")
    print(f"Zmienność (Wariancja) Centroidu: {std_centroid:.2f} Hz")
    print(f"Wartość cechy średniej:{mean_centroid/(samplerate/2)}")
    print(f"Wartość cechy wariancji:{std_centroid/(samplerate/2)}")
    return [mean_centroid/(samplerate/2),std_centroid/(samplerate/2)]

meanstd("songs/cryptopsy.wav")