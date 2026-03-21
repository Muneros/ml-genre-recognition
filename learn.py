import numpy as np
import matplotlib.pyplot as plt
import scipy.fft as scft
import pyaudio as pyad
freqs = np.array([10, 50, 100, 240, 480, 440, 950, 67, 670])

def sinusoid(fb):
    t = np.linspace(0, 1, 2000)
    sin_vals = []
    for i in fb:
        sin_vals.append(np.exp(1j * 2 * np.pi * t * i))
    return sin_vals, t

sins, t = sinusoid(freqs)
sinsum = np.sum(sins, axis=0)

fourier_sin_sum = scft.fft(sinsum)
xf = scft.fftfreq(len(t), t[1] - t[0])

fig1, ax1 = plt.subplots()
ax1.plot(t[:2000], sinsum[:2000].real, "-r")
ax1.plot(t[:2000], np.zeros(2000), "-k")
plt.show()

fig2, ax2 = plt.subplots()
ax2.plot(xf[:2000], np.abs(fourier_sin_sum)[:2000], "-r")
ax2.plot(xf[:2000], np.zeros(2000), "-k")
plt.show()

#MEAN STD WITH SPECTROGRAM IN #
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile
import scipy.fft as scft




def mean_and_std_feature_extraction(filename):
    samplerate, data = wavfile.read(filename)
    if len(data.shape) > 1:
        data = data.mean(axis=1)

    data = data.astype(np.float32) / 32768.0
    data_table = [] 
    chunk_size = 2048
    i = 1
    centroids=[]
    freqs = scft.fftfreq(chunk_size, 1/samplerate)[:chunk_size//2] #ONLY POSITIVE VALUES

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
            
        fft_values = scft.fft(chunk * window)
        amplitude = np.abs(fft_values)
        #db_spectrum = 20 * np.log10(amplitude + 1e-9)
        #spectrogram_data.append(db_spectrum[:chunk_size//2])
        
        suma_amplitud = np.sum(amplitude[:chunk_size//2])
        
        
        if suma_amplitud > 0:
            centroid = np.sum(freqs * amplitude[:chunk_size//2]) / suma_amplitud
        else:
            centroid = 0.0
            
        centroids.append(centroid)

    
    #GENERACJA SPEKTROGRAMU DLA WIZUWALIZACJI DANYCG
    #spectrogram_matrix = np.array(spectrogram_data).T


    #plt.figure(figsize=(12, 6)) 
    #plt.imshow(spectrogram_matrix, aspect='auto', origin='lower', 
            #cmap='viridis', extent=[0, len(data_table), 0, samplerate/2],
            #vmin=-80, vmax=50)

    #plt.title(f"Spektrogram Utworu - {filename}")
    #plt.xlabel("Czas (nr chunku)")
    #plt.ylabel("Częstotliwość (Hz)")
    
    #plt.colorbar(label='Amplituda [dB]')
    #plt.show()
    
    mean_centroid = np.mean(centroids)
    std_centroid = np.std(centroids)

    print(f"Średni Środek Ciężkości: {mean_centroid:.2f} Hz")
    print(f"Zmienność (Wariancja) Centroidu: {std_centroid:.2f} Hz")
    print(f"Wartość cechy średniej:{mean_centroid/(samplerate/2)}")
    print(f"Wartość cechy wariancji:{std_centroid/(samplerate/2)}")
    return [mean_centroid/(samplerate/2),std_centroid/(samplerate/2)]


#mean_and_std_feature_extraction(filename)