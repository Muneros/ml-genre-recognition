import numpy as np
import scipy.fft  as scft
import librosa
import matplotlib.pyplot as plt

from fourier import FFT

def mfcc_extraction(filename):    
    def hztomel(freq):
        return 2595*np.log10(1+freq/700)
    def meltohz(mel):
        return 700*(10**(mel/2595)-1)
    
    #read file and cut it up into chunks in data_table
    data, samplerate = librosa.load(filename, sr=22050)
    if len(data.shape) > 1:
        data = data.mean(axis=1)

    data = data.astype(np.float32) / 32768.0
    data_table = [] 
    chunk_size = 2048
    i = 1
   
     #ONLY POSITIVE VALUES

    while (i + 1) * chunk_size < len(data):
        audio_chunk = data[i * chunk_size : (i + 1) * chunk_size]
        data_table.append(audio_chunk) 
        i += 1

    #Calculate Mel values and energy values
    bound_low_mel=hztomel(0)
    bound_high_mel=hztomel(samplerate/2)-1
    Mel_Scale=np.linspace(bound_low_mel,bound_high_mel,28)# 28 Indices, 26 is standard + 0 and 1024
    HZ_scale=meltohz(Mel_Scale)
    indices=np.round((chunk_size +1)/samplerate *HZ_scale).astype(int)

    #Building Filter for MEL
    triangle_matrix = np.zeros((26, int(chunk_size/2)))
    
    for m, row in enumerate(triangle_matrix):
        left = indices[m]
        mid = indices[m+1]
        right = indices[m+2]
        
        for y in range(len(row)):
            if left <= y < mid:
                if (mid - left) > 0: 
                    row[y] = (y - left) / (mid - left)
            elif y == mid:
                row[y] = 1.0
            elif mid < y <= right:
                if (right - mid) > 0:
                    row[y] = (right - y) / (right - mid)

    #Normalize the chunks and apply hanning window
    for i in range(len(data_table)):
        chunk = data_table[i]
        window = np.hanning(len(chunk)) 
        
        rms = np.sqrt(np.mean(chunk**2))
        if rms > 0:
            chunk = chunk / rms
            
     #Calculate Power spectrum of the song       
        fft_values = scft.fft(chunk * window)
        amplitude = np.abs(fft_values)[:chunk_size//2]
        power_spectrum = (amplitude**2)/chunk_size
        
        # MAKE IT SO THAT THE FILTERS ARE MULTIPLIED WITH THE POWER SPECTRUM OF THE SONG
        mel_energies = np.dot(triangle_matrix, power_spectrum) 
        # print(mel_energies) 
        
        log_energies = np.log(mel_energies + 1e-9)
        # print(log_energies)

        #DISCRETE COSINE TRANSFORMATION
        data_table[i] = scft.dct(log_energies,type=2,norm='ortho')

    return np.array(data_table)





def plot_mfcc(mfcc_features, title="Współczynniki MFCC"):
    
    mfcc_data = mfcc_features[:, 1:].T
    
    plt.figure(figsize=(10, 4))
    
    
    plt.imshow(mfcc_data, aspect='auto', origin='lower', cmap='viridis')
    
    plt.title(title)
    
    plt.ylabel('Numer współczynnika MFCC (1-25)')
    plt.xlabel('Ramka czasu (Chunk)')
    
   
    plt.colorbar(format='%+2.0f')
    
    plt.tight_layout()
    plt.show()


def normalize_mfcc(data):
    
    scaled_data = (data - np.min(data)) / (np.max(data) - np.min(data) + 1e-8)
    
    return scaled_data
#e=mfcc_extraction("songs/blues/blues.00001.wav")
#e=normalize_mfcc(e)
#print (e[30])
#plot_mfcc(e)