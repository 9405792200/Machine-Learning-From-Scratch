from pandas import read_csv
from numpy import sum, square

def printLine():
    print('--------------------------------------------')

class MyLinearRegression:
    def __init__(self):
        self.m = None
        self.b = None
    
    def fit(self, X_train,Y_train):
        mean_X = X_train.mean()
        mean_Y = Y_train.mean()
        
        m_numerator = sum((X_train - mean_X) * (Y_train - mean_Y))
        m_denominator = sum(square(X_train - mean_X))        
        self.m = m_numerator / m_denominator
        
        self.b = mean_Y - self.m * mean_X        
    
    def predict(self, X_test):
        y = self.m * X_test + self.b
        return y
        
placementDf = read_csv('placement.csv')
print(placementDf.shape)
printLine()
print(placementDf.sample(10))
printLine()

myLinRegObj = MyLinearRegression()
myLinRegObj.fit(X_train=placementDf['cgpa'], Y_train=placementDf['package'])
print('Slope m = {0}'.format(myLinRegObj.m))
print('Y intercept = {0}'.format(myLinRegObj.b))
printLine()

cgpa = 6.73
p_pkg = myLinRegObj.predict(cgpa)
print('For cgpa = {} package = {}'.format(cgpa, p_pkg))
printLine()