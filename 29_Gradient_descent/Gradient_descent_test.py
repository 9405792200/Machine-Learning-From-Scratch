from pandas import read_csv
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt 
from matplotlib.animation import FuncAnimation
from numpy import sum

def printLine():
    print('----------------------------------------------')

class myGradientDescent:
    def __init__(self, startCoeff=0, startInt=0, learningRate=0.001, numOfIteration=1000):
        self.coefficient = startCoeff    #Initial slope of line 
        self.intercept   = startInt      #Initial Y-Intercept
        self.eta         = learningRate  #eta to store learning rate
        self.max_iter    = numOfIteration#max_iter to store number of iteration  
        self.interceptList = list()
        self.coefficientList = list()
        self.iterList = list()
    
    def fit(self, X_train, Y_train):
        n = X_train.shape[0] #To get total number of rows         
        for iter in range(1, self.max_iter + 1): #Run loop upto input max_iter
            #Note = This is same as Batch Gradient Descent.In Batch Gradient Descent entire train dataframe is used to calculate slope i.e intercept & coefficient
            slopeIntercept = -2/n * sum(Y_train - X_train * self.coefficient - self.intercept) #This partial derivative of MSE w.r.t intercept(b)
            self.intercept = self.intercept - self.eta * slopeIntercept #new_b = old_b - eta * (dLossFunc/db)
            
            slopeCoefficient = -2/n * sum(X_train*(Y_train - X_train * self.coefficient - self.intercept )) #This partial derivative of MSE w.r.t coefficient(m)
            self.coefficient = self.coefficient - self.eta * slopeCoefficient #new_m = old_m - eta * (dLossFunc/dm)             
            
            self.interceptList.append(self.intercept) #just to store intercept values 
            self.coefficientList.append(self.coefficient) #just to store coefficient value
            self.iterList.append(iter) #just to store index
            
        self.coefficient = self.coefficientList[-1]
        self.intercept   = self.interceptList[-1]
        print('By Gradient Descent Algorithm :->')
        print('final coefficient = {0}'.format(self.coefficient))
        print('final intercept = {0}'.format(self.intercept))   
        printLine()    
        
def plotGraph(self, placementDf,iterList, interceptList, coefficientList):
    if self == 0 or self%50 == 0: #This if condition is just to save ploting time, you can remove this if condition  
        plt.subplot(1,3,1)  
        plt.cla() # To clear current axis    
        plt.scatter(x=placementDf['cgpa'], y=placementDf['package'])
        y_Pred = coefficientList[self]*placementDf['cgpa'] + interceptList[self]   
        plt.plot(placementDf['cgpa'].to_numpy(), y_Pred.to_numpy())
        plt.xlabel('cgpa')
        plt.ylabel('package')
        
        plt.subplot(1,3,2)
        plt.plot(gdObj.iterList[:self], gdObj.interceptList[:self])   
        plt.xlabel('Steps={0}'.format(self))
        plt.ylabel('Intercept(b)')
        
        plt.subplot(1,3,3)
        plt.plot(gdObj.iterList[:self], gdObj.coefficientList[:self])
        plt.xlabel('Steps={0}'.format(self))
        plt.ylabel('Coefficient(m)')
   
placementDf = read_csv('placement.csv')
printLine()
dfShap = placementDf.shape
print('Shape of DataFrame = {0}'.format(dfShap))
printLine()
print(placementDf.sample(10))
printLine()

linRegObj = LinearRegression()
linRegObj.fit(placementDf[['cgpa']], placementDf['package'])
print('By sklearn LinearRegression() :->')
print('coefficient = {0}'.format(linRegObj.coef_))
print('intercept = {0}'.format(linRegObj.intercept_))
printLine()

gdObj = myGradientDescent(startCoeff=100, startInt=100, learningRate=0.01, numOfIteration=27000)
gdObj.fit(placementDf['cgpa'], placementDf['package'])
ani = FuncAnimation(fig=plt.gcf(), func=plotGraph, fargs=(placementDf, gdObj.iterList, gdObj.interceptList, gdObj.coefficientList),interval=0,cache_frame_data=False)
plt.show()