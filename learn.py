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