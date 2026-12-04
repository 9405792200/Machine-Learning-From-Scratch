from pandas import read_csv
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def printLine():
    print('------------------------------------------------------------------------------------')

diabetesDf = read_csv('diabetes.csv')
printLine()
shape = diabetesDf.shape
print('diabetesDf shape = {}'.format(shape))
printLine()
print('DataFame Sample :->')
print(diabetesDf.sample(5))
printLine()

nullInfoDf = diabetesDf.isnull().sum().reset_index()
nullInfoDf.columns = ['Col Name','Count']
print('Null Information :->')
print(nullInfoDf)
printLine()

YColName = 'target'
XColName = diabetesDf.columns.tolist()
XColName.remove(YColName)
print('XColName = {}'.format(XColName))
print('YColName = {}'.format(YColName))
printLine()

X_train, X_test, Y_train, Y_test = train_test_split(diabetesDf[XColName], diabetesDf[YColName], test_size=0.2)

linRegModel = LinearRegression()
linRegModel.fit(X_train, Y_train)
Y_linRegPredVal = linRegModel.predict(X_test)
meanAbsError=mean_absolute_error(y_true=Y_test, y_pred=Y_linRegPredVal)
meanSqrError=mean_squared_error(y_true=Y_test, y_pred=Y_linRegPredVal)
r2Score=r2_score(y_true=Y_test, y_pred=Y_linRegPredVal)
print('LinearRegression Model Output :->')
print('Feature Name = {}'.format(linRegModel.feature_names_in_))
print('Coefficient = {}'.format(linRegModel.coef_.tolist()))
print('Intercept = {}'.format(linRegModel.intercept_))
print('Mean Absolure Error = {}'.format(meanAbsError))
print('Mean Squared Error = {}'.format(meanSqrError))
print('r2 Score = {}'.format(r2Score*100))
printLine()

#Linear least squares with l2 regularization.It will add penalty to cost function which is new_cost = MSE + alpha * (b1^2+b2^2+..+bm^2) where bm are coefficients
linRidModel = Ridge(alpha=0.01) 
linRidModel.fit(X_train, Y_train)
Y_linRidPredVal = linRidModel.predict(X_test)
meanAbsError=mean_absolute_error(y_true=Y_test, y_pred=Y_linRidPredVal)
meanSqrError=mean_squared_error(y_true=Y_test, y_pred=Y_linRidPredVal)
r2Score=r2_score(y_true=Y_test, y_pred=Y_linRidPredVal)
print('Ridge Model Output :->')
print('Feature Name = {}'.format(linRidModel.feature_names_in_))
print('Coefficient = {}'.format(linRidModel.coef_.tolist()))
print('Intercept = {}'.format(linRidModel.intercept_))
print('Mean Absolure Error = {}'.format(meanAbsError))
print('Mean Squared Error = {}'.format(meanSqrError))
print('r2 Score = {}'.format(r2Score*100))
printLine()
