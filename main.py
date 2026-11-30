import cmath
import numpy as np

def wnk(k, n, N, i):
    # This function makes the code much cleaner and is just a shorthand for the
    # complex values in the DFT (see equation one)
    # note the i here is shorthand for inverse
    return cmath.exp(2j * cmath.pi * k * n / N) if i == True else cmath.exp(-2j * cmath.pi * k * n / N)

# Build understanding by first doing the DFT
# Also use as a sanity check and simplification for the FFT
# I let the 1/N term be a toggle to compare my results with online calculators
def dft(x, normalize = False, inverse = False):
    N = len(x)
    X = []
    mults = 0
    # counter for total multiplication operations to verify speed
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
    # So M is shorthand for N/2, and assuming we have a ^2 input this can
    # be used for both the odd and even results later

    f = x[0::2] # even indexed samples
    g = x[1::2] # odd indexed samples

    F, mults_F = dft(f, False, inverse)
    G, mults_G = dft(g, False, inverse)
    mults = mults_F + mults_G

    # Do not normalize f and g!
    # We want to divide the result by N not M

    X = [0j] * N
    for k in range(N):
        X[k] = F[k % M] + wnk(k, 1, N, inverse) * G[k % M]
        # all this line does is for every k iteration, add together the even + odd components.
        # what is tricky here is that operation k % M. This is where the FFT savings happen.
        # From an earlier proof we know that F[k + N/2] = F[k].
        # We are like "resetting the clock" if you will once k reaches
        # M to capitalize on that fact and make the savings.
        mults += 1

    if normalize: X = [Xk / N for Xk in X]
    # We need to divide every part of the X[k] array by N

    return X, mults

# this is an implementation of the two-dimensional FFT as seen in problem four.
def advanced_fft(x, normalize = False, inverse=False):

    cols = [simple_fft(col, normalize, inverse)[0] for col in zip(*x)]
    # First we need our column transform. The syntax here is tricky so note
    # * breaks down x[n1,n2] into a bunch of rows, then zip transposes it
    # so for each column made by zip, we take its fft

    Z = [row for row in zip(*cols)]
    # Transpose back so Z is a list of rows: Z[k1][n2]
    # Hopefully this helps to clarify the cols line above

    return [simple_fft(row, normalize, inverse)[0] for row in Z]
    # complete the process with the fft for each row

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

    print("Demo for problem 4:")
    x = [[1, 2, 3, 4],
         [5, 6, 7, 8],
         [9, 10, 11, 12],
         [13, 14, 15, 16]]

    print(np.round(advanced_fft(x, False, False), 2))
    print(np.fft.fft2(x))
    print("Results match numpys fft")
    print(np.round(advanced_fft((advanced_fft(x, True, False)), False, True), 2))
    print("Inverting the normalized X[k] gets us back to x[n]")
