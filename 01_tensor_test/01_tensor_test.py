import numpy as np

def printFunction(element):    
    dimention = element.ndim #ndim - it will return dimension of tensor. 0 in case of scalar, 1 in case of vector, 2 in case of matrix etc
    shape     = element.shape#shape- it will return number of rows & columns in each dimension.    
    size      = element.size #size - it will return total number of element in tensor (dim*rows*columns)
    print("Data = {0}".format(element))
    print("dimention = {0}".format(dimention))
    print("shape = {0}".format(shape))
    print("Size = {0}".format(size))
    print("------------------------------------------------------")

#Example of 0D-Tensor/Scalar
element = np.array(4)
printFunction(element)

#Example of 1D-Tensor/Vector
element = np.array([99,80,87,45])
printFunction(element) 

#Example of 2D-Tensor
element = np.array([
    [1,2,3,4],[5,6,7,8],[6,7,8,9]
])
printFunction(element)

#Example of 3D-Tensor
element = np.array([
    [[1,2,3,4],[5,6,7,8],[6,7,8,9],[8,9,1,2]],
    [[1,5,6,7],[6,8,8,9],[8,9,6,8],[8,9,1,2]],
    [[7,2,3,5],[7,1,2,3],[9,4,1,6],[8,9,1,2]],
    [[17,12,13,15],[37,11,12,13],[59,24,11,6],[8,9,1,2]]
    ])
printFunction(element)
