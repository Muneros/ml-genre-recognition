import numpy as np

TWIDDLE_CACHE = {}

def FFT(x):
    x = np.asarray(x, dtype=complex)
    N = x.shape[0]
    
    if N <= 1:
        return x
        
    even = FFT(x[0::2])
    odd = FFT(x[1::2])
    
    twiddle_factors = np.exp(-2j * np.pi * np.arange(N // 2) / N)
    
    combined_low = even + twiddle_factors * odd
    combined_high = even - twiddle_factors * odd
    
    return np.concatenate([combined_low, combined_high])