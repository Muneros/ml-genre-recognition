import numpy as np

TWIDDLE_CACHE = {}

def FFT(x):
    x = np.asarray(x, dtype=complex)
    N = x.shape[0]
    
   
    if N <= 32: 
        if N not in TWIDDLE_CACHE:
            n = np.arange(N)
            k = n.reshape((N, 1))
            
            TWIDDLE_CACHE[N] = np.exp(-2j * np.pi * k * n / N)
            
        return np.dot(TWIDDLE_CACHE[N], x)
    
    
    X_even = FFT(x[::2])
    X_odd = FFT(x[1::2])
    
    
    half_N = N // 2
    if N not in TWIDDLE_CACHE:
        
        TWIDDLE_CACHE[N] = np.exp(-2j * np.pi * np.arange(half_N) / N)
        
    factor = TWIDDLE_CACHE[N]
    
    term = factor * X_odd
    return np.concatenate([X_even + term, X_even - term])