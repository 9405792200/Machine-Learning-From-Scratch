from numpy import exp
import matplotlib.pyplot as plt

x = list(range(-10,10,1))
y_sigmoidOutput = []
y_derivative = []

#In NumPy, numpy.exp() the primary function for calculating the exponential of elements is numpy.exp(). 
#This function computes (e^x) for each element x in the input array, where (e) is Euler's number (approximately 2.71828).
for eachx in x:
    sigMoidOutput = 1/(1 + exp(-eachx)) #This is sigmoid output
    derivativeSigmoidOutput = sigMoidOutput * (1 - sigMoidOutput) #This is derivative of sigmoid function
    y_sigmoidOutput.append(sigMoidOutput)
    y_derivative.append(derivativeSigmoidOutput)

plt.plot(x, y_sigmoidOutput, label='sigmoid')
plt.plot(x, y_derivative, label='Derivative of sigmoid')
plt.grid()
plt.legend()
plt.show()