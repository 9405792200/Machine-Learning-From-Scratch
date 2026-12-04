from pandas import read_csv, DataFrame
from numpy.linalg import inv #here linalg is refer to linear algebra 

def printLine():
    print('----------------------------------------------------------')

class myMultipleLinearReg:
    def __init__(self):
        self.coefficients = None
        self.intercept    = None
        self.feature_names_in = None
    
    def fit(self, X_train, Y_train):
        colNames = X_train.columns.tolist()
        self.feature_names_in = colNames.copy()  
        
        X_train['One'] = 1  #Add Column to X_train with value 1, because it is part of formula  
        colNames.insert(0, 'One')
        X_train = X_train[colNames]  #To change column sequence of DataFrame 
        
        X_train_transpose = X_train.T #To transpose X_train (i.e convert rows to columns )
       
        Calcoefficients = inv(X_train_transpose @ X_train) @ X_train_transpose @ Y_train #Here @ used for matrix multiplication  
        Calcoefficients = Calcoefficients.tolist()
        self.intercept = Calcoefficients[0]
        self.coefficients = Calcoefficients[1:]        
    
    def predict(self, X_test):
        result = X_test['area'] * self.coefficients[0] +  X_test['age'] * self.coefficients[1] + self.intercept
        return result.to_numpy().item()

homePriceDf = read_csv('homeprices.csv')
printLine()
print('Shape of Df = {0}'.format(homePriceDf.shape))
printLine()
print('Sample DataFrame :->')
print(homePriceDf.sample(3))
printLine()

X = homePriceDf[['area','age']]
Y = homePriceDf['price']

modelObj = myMultipleLinearReg()
modelObj.fit(X,Y)
#------ Code for prediction ---------------------
area = 3600
age  = 30
p_price = modelObj.predict(DataFrame(data=[[area, age]], columns=['area','age']))
print('Prediction Value :-> ')
print('For area={0} & age={1} Price={2}'.format(area, age, p_price))
printLine()

slope_m = modelObj.coefficients #It will return coefficients of features
y_intercept = modelObj.intercept #It will return Y intercept when x=0
print('Feature Names = {0}'.format(modelObj.feature_names_in))
print('coefficients of features = {0}'.format(slope_m))
print('Y intercept = {0}'.format(y_intercept))
printLine()