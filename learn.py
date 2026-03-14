import numpy as np
import matplotlib.pyplot as plt
import scipy.fft as scft
fb1= 400 #frequency
fb2=440
fb3=480
def sinusoid(fb):
    t=np.linspace(0,1,100)
    sin_vals=np.array([])
    
    sin_vals=(np.e**(1j*2*np.pi*t*fb ))
    return sin_vals





sin1=sinusoid(fb1)
sin2=sinusoid(fb2)
sin3=sinusoid(fb3)
sum=sin1+sin2+sin3
fourier_sin_sum=scft.fft(sum)
#fourier_sin2=scft.fft(sin2)
#fourier_sin3=scft.fft(sin3)
fig1,ax1=plt.subplots()
ax1.plot(sin1,"-r")
ax1.plot(sin2,'-b')
ax1.plot(sin3,'-g')
ax1.plot(np.zeros(100),"-k")
plt.show()
#print(fourier_sin)
fig2,ax2=plt.subplots()
ax2.plot(np.abs(fourier_sin_sum),"-r")
#ax2.plot(np.abs(fourier_sin2),"-b")
#ax2.plot(np.abs(fourier_sin3),"-g")
ax2.plot(np.zeros(100),"-k")
plt.show()