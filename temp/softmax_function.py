from numpy import exp, set_printoptions
import matplotlib.pyplot as plt

set_printoptions(suppress=True)
x = list(range(-10,10,1))
y_softmaxOutput = []

#In NumPy, numpy.exp() the primary function for calculating the exponential of elements is numpy.exp(). 
#This function computes (e^x) for each element x in the input array, where (e) is Euler's number (approximately 2.71828).
denominator = sum(exp(x))
for eachx in x:
    numerator = exp(eachx)    
    softmaxOutput = numerator/denominator   
    y_softmaxOutput.append(softmaxOutput)

plt.plot(x, y_softmaxOutput, label='softmax function')
plt.grid()
plt.legend()
plt.show()