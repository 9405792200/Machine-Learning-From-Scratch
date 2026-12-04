from pandas import read_csv
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler 
from numpy import ones
from random import sample

def printLine():
    print('------------------------------------------')

class myStochasticGradientDescent:
    def __init__(self, learningRate=0.001, max_iter=1000):
        self.intercept = None
        self.coef      = None
        self.feature_names_in = None
        self.eta = learningRate
        self.max_iter = max_iter
    
    def fit(self, X_train, Y_train):
        n = X_train.shape[0] #Number of rows, used in randint() function, to generate row index 
        m = X_train.shape[1] #Number of features
        self.intercept = 0   #initial value of intercept.It can be anything 
        self.coef = ones(m)  #initial value of Coefficient.It can be anything 
        self.feature_names_in = X_train.columns.tolist()        
        
        for index in range(1, self.max_iter + 1): 
            randomIndex = rowID = sample(range(0, n), k=1)[0] #Select random rows, as per provided k value. here it is 1   
            X = X_train.iloc[randomIndex] #Random input row
            Y = Y_train.iloc[randomIndex] #Random target value
            #Note = In Stochastic Gradient Descent only one random row of dataframe is used to calculate slope i.e intercept & coefficient
            Y_hat = self.intercept + self.coef @ X #@ used for matrix multiplication            
            intercept_derivative = -2 * (Y - Y_hat)  #partial derivative of Loss function w.r.t intercept                                
            self.intercept = self.intercept - self.eta * intercept_derivative     
            
            coeff_derivative = -2 * X * (Y - Y_hat) #partial derivative of Loss function w.r.t coefficients                     
            self.coef = self.coef - self.eta * coeff_derivative
        
        print('Intercept & Coefficient values by Stochastic Gradient Descent():->')
        print('Feature Names = {0}'.format(self.feature_names_in))
        print('Intercept = {0}'.format(self.intercept))
        print('Coefficient = {0}'.format(self.coef.tolist()))
        printLine()

homepriceDf = read_csv('homeprices.csv')
printLine()
shape = homepriceDf.shape
print('Shape of Dataframe = {0}'.format(shape))
printLine()
print(homepriceDf.sample(3))
printLine()

XColNames = homepriceDf.columns.tolist()
XColNames.remove('price')
YColName = 'price'

print('XColNames = {0}'.format(XColNames))
print('YColName  = {0}'.format(YColName))
printLine()

stdSclObj = StandardScaler()
homepriceDf[XColNames] = stdSclObj.fit_transform(homepriceDf[XColNames])

linRegObj = LinearRegression()
linRegObj.fit(homepriceDf[XColNames], homepriceDf[YColName])
print('Intercept & Coefficient values by LinearRegression():->')
print('Feature Names = {0}'.format(linRegObj.feature_names_in_))
print('Intercept = {0}'.format(linRegObj.intercept_))
print('Coefficient = {0}'.format(linRegObj.coef_))
printLine()

sgdObj = myStochasticGradientDescent(learningRate=0.1, max_iter=500)
sgdObj.fit(homepriceDf[XColNames], homepriceDf[YColName])