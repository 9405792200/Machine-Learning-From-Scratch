from pandas import read_csv
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler 
from random import sample
from numpy import ones, sum

def printLine():
    print('--------------------------------------------------')

class myMinibatchGradientDescent:
    def __init__(self, learningRate=0.001, max_iter=1000, batch_size=3):
        self.intercept = None
        self.coef = None
        self.feature_names_in = None
        self.eta = learningRate
        self.max_iter = max_iter
        self.batch_size = batch_size
    
    def fit(self, X_train, Y_train):        
        n = self.batch_size #To get batch size
        m = X_train.shape[1] #To get number of columns i.e number of coefficients
        totalNoOfRows = X_train.shape[0]  #To get number of rows
        self.feature_names_in = X_train.columns.tolist() #just to store columns names
        self.intercept = 0 #initial value of intercept. it can be anything 
        self.coef = ones(m) #initial values of coefficients. It can be anything
                
        for index in range(1, self.max_iter + 1):
            rowID = sample(range(0, totalNoOfRows), k=n) #Select random rows, as per provided batch size   
            #Note = In Mini batch Gradient Descent, mini batch dataframe of entire train dataframe is used.To calculate slope i.e intercept & coefficient
            Y_hat = self.intercept + X_train.iloc[rowID] @ self.coef # Here @ used for matrix multiplication
            intercept_derivative = -2/n * sum(Y_train.iloc[rowID] - Y_hat) #partial derivative of Loss function w.r.t intercept           
            self.intercept = self.intercept - self.eta * intercept_derivative
        
            coef_derivative = -2/n * (Y_train.iloc[rowID] - Y_hat) @ X_train.iloc[rowID] #partial derivative of Loss function w.r.t coefficients,Here @ used for matrix multiplication
            self.coef = self.coef - self.eta * coef_derivative
            
        print('Intercept & Coefficient values by MiniBatchGradientDescent():->')
        print('Feature Names = {0}'.format(self.feature_names_in))
        print('Intercept = {0}'.format(self.intercept))
        print('Coefficient = {0}'.format(self.coef.tolist()))
        printLine()

homepriceDf = read_csv('homeprices.csv')
printLine()
print('Shape of dataframe = {}'.format(homepriceDf.shape))
printLine()
print(homepriceDf.sample(4))
printLine()

YcolName = 'price'
XcolName = homepriceDf.columns.tolist()
XcolName.remove(YcolName)
print('XcolName = {}'.format(XcolName))
print('YcolName = {}'.format(YcolName))
printLine()

stdSclObj = StandardScaler()
homepriceDf[XcolName] = stdSclObj.fit_transform(homepriceDf[XcolName])

linRegObj = LinearRegression()
linRegObj.fit(homepriceDf[XcolName], homepriceDf[YcolName])
print('Intercept & Coefficient values by LinearRegression():->')
print('Feature Names = {0}'.format(linRegObj.feature_names_in_))
print('Intercept = {0}'.format(linRegObj.intercept_))
print('Coefficient = {0}'.format(linRegObj.coef_))
printLine()

mbgdObj = myMinibatchGradientDescent(learningRate=0.01, max_iter=500, batch_size=3)
mbgdObj.fit(homepriceDf[XcolName], homepriceDf[YcolName])