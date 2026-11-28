import cmath
import numpy as np

def wnk(k, n, N, i):
    return cmath.exp(2j * cmath.pi * k * n / N) if i == True else cmath.exp(-2j * cmath.pi * k * n / N)

# Build understanding by first doing the DFT
# Also use as a sanity check and simplification for the FFT
# I let the 1/N term be a toggle to compare my results with online calculators
def dft(x, normalize = False, inverse = False):
    N = len(x)
    X = []
    mults = 0
    for k in range(N):
        total = 0j
        for n in range(N):
            total += x[n] * wnk(k,n,N, inverse)
            mults += 1
        X.append(total/N) if normalize else X.append(total)
    return X, mults

# this is an implementation of the FFT as done in equation 3
def simple_fft(x, normalize = False, inverse = False):
    N = len(x)
    M = N // 2 # // is just Integer division

    f = x[0::2] # even indexed samples
    g = x[1::2] # odd indexed samples

    F, mults_F = dft(f, False, inverse) # M-point DFT of f, M values of k, M products each
    G, mults_G = dft(g, False, inverse) # M-point DFT of g
    mults = mults_F + mults_G

    # Do not normalize f and g!
    # We want to divide the result by N not M

    X = [0j] * N
    for k in range(N):
        X[k] = F[k % M] + wnk(k, 1, N, inverse) * G[k % M]
        mults += 1

    if normalize: X = [Xk / N for Xk in X]

    return X, mults

if __name__ == '__main__':
    print("")
    print("Demo for problem 2:")
    x = [2, 3, 4, 5]
    result, mults = simple_fft(x, True, False)
    print("one split multiplications:", mults)
    print(np.round(result, 2))
    result, mults = dft(x, True, False)
    print("DFT multiplications:", mults)
    print(np.round(result, 2))
    print("compare results with numpy fft:")
    print(np.round(np.fft.fft(x), 2))
    print("")

    print("Demo for problem 3:")
    # Note that to properly invert X[k], it must be normalized first.
    x = [0, 1, 1, 0, 1, 1, 1, 0]
    result, mults = simple_fft(x, True, False)
    print("find FFT to get X[k]: ")
    print(np.round(result, 2))
    invertedresult, mults = simple_fft(result, False, True)
    print("invert back to x[n]:")
    print(np.round(invertedresult, 2))
    print("")

