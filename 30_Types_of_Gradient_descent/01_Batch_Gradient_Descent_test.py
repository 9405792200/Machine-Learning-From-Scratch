from pandas import read_csv 
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from numpy import ones, sum

def printLine():
    print('------------------------------------------------------------')

class myBatchGradientDescent:
    def __init__(self, learningRate=0.001, max_iter=1000):
        self.eta = learningRate
        self.max_iter = max_iter #To define epochs
        self.coeff = None
        self.intercept = None
        self.feature_names_in = None
    
    def fit(self, X_train, Y_train):
        n = X_train.shape[0] #To get number of rows 
        m = X_train.shape[1] #To get number of columns i.e number of coefficients
        self.intercept = 0 #initial value of intercept. it can be anything 
        self.coeff = ones(m) #initial values of coefficients. It can be anything
        self.feature_names_in = X_train.columns.tolist() #just to store columns names
        for index in range(1, self.max_iter+1): #Iterate through max_iter
            #Note = In Batch Gradient Descent entire train dataframe is used to calculate slope i.e intercept & coefficient
            Y_hat = self.intercept + (X_train @ self.coeff)# Here @ used for matrix multiplication            
            intercept_derivative = -2/n * sum(Y_train - Y_hat) #partial derivative of Loss function w.r.t intercept           
            self.intercept = self.intercept - self.eta * intercept_derivative
            
            coeff_derivative = -2/n * ((Y_train - Y_hat)@X_train)#partial derivative of Loss function w.r.t coefficients                     
            self.coeff = self.coeff - (self.eta * coeff_derivative)      
                    
        print('coefficients & intercept using Batch Gradient Descent :->')
        print('Features Names = {0}'.format(self.feature_names_in))
        print('coefficients = {0}'.format(self.coeff.tolist()))
        print('Intercept = {0}'.format(self.intercept))
        printLine()
        
homepriceDf = read_csv('homeprices.csv')
printLine()
shape = homepriceDf.shape
print('Shape of DataFrame = {0}'.format(shape))
printLine()
print(homepriceDf.sample(3))
printLine()

XColName = homepriceDf.columns.tolist()
XColName.remove('price')
YColName = 'price'
print('XColName = {0}'.format(XColName))
print('YColName = {0}'.format(YColName))
printLine()

stdSclObj = StandardScaler()
homepriceDf[XColName] = stdSclObj.fit_transform(homepriceDf[XColName])

linRegObj = LinearRegression()
linRegObj.fit(homepriceDf[XColName], homepriceDf[YColName])
print('coefficients & intercept using LinearRegression() :->')
print('Features Names = {0}'.format(linRegObj.feature_names_in_))
print('coefficients = {0}'.format(linRegObj.coef_))
print('Intercept = {0}'.format(linRegObj.intercept_))
printLine()

bgdObj = myBatchGradientDescent(learningRate=0.1, max_iter=200)
bgdObj.fit(homepriceDf[XColName], homepriceDf[YColName])