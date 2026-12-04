from pandas import read_csv
from sklearn.linear_model import LinearRegression, SGDRegressor
from sklearn.model_selection import train_test_split

def printLine():
    print('----------------------------------------------------------------------')

diabetesDf=read_csv('diabetes.csv')
printLine()
shape = diabetesDf.shape
print('Shape = {}'.format(shape))
printLine()
print('Sample Data :->')
print(diabetesDf.sample(10))
printLine()

nullInfoDf = diabetesDf.isnull().sum().reset_index()
nullInfoDf.columns = ['Col Name','Count']
print('Null Information DataFrame :->')
print(nullInfoDf)
printLine()

YcolName = 'target'
XcolName = diabetesDf.columns.tolist()
XcolName.remove(YcolName)
print('XcolName = {}'.format(XcolName))
print('YcolName = {}'.format(YcolName))
printLine()

X_train, X_test, Y_train, Y_test = train_test_split(diabetesDf[XcolName], diabetesDf[YcolName], test_size=0.2)

linRegObj = LinearRegression()
linRegObj.fit(X_train, Y_train)
testScore = linRegObj.score(X_test, Y_test)
diabetesDf['linreg_pvalue'] = linRegObj.predict(diabetesDf[XcolName])
print('LinearRegression Model :->')
featCoeffDict = dict(zip(linRegObj.feature_names_in_, linRegObj.coef_.tolist()))
print('Feature Coefficients Dictionary:->')
print(featCoeffDict)
print('Intercept     = {}'.format(linRegObj.intercept_))
print('Model Test Score = {0}'.format(testScore * 100))
printLine()

sgdRegObj = SGDRegressor(max_iter=20000, learning_rate='adaptive')#Create SGDRegressor obj,here it is Stochastic Gradient Descent
sgdRegObj.fit(X_train, Y_train) #Fit model with train data 
testScore = sgdRegObj.score(X_test, Y_test)
diabetesDf['sgdreg_pvalue'] = sgdRegObj.predict(diabetesDf[XcolName])
print('SGDRegressor Model :->')
featCoeffDict = dict(zip(sgdRegObj.feature_names_in_, sgdRegObj.coef_.tolist()))
print('Feature Coefficients Dictionary:->')
print(featCoeffDict)
print('Intercept     = {}'.format(sgdRegObj.intercept_[0]))
print('Model Test Score = {0}'.format(testScore * 100))
printLine()

diabetesDf.to_csv('predicted.csv', index=False)