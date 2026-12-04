import numpy as np

data = np.array([5,8,15,18,25])
meanValue = np.mean(data) #To calculate average value of data 
stdValue = np.std(data)   #To calculate standard deviation of data 

print("Data = {0}".format(data))
print("Mean = {0}".format(meanValue))
print("Standard Deviation = {0}".format(stdValue))
