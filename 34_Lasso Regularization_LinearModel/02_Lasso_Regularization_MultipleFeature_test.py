from pandas import read_csv 
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression,Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def printLine():
    print('-----------------------------------------------------------------------------------')

diabetesDf = read_csv('diabetes.csv')
printLine()
print('Shape of DataFrame = {}'.format(diabetesDf.shape))
printLine()
print(diabetesDf.sample(10))
printLine()

YColName = 'target'
XColName = diabetesDf.columns.tolist()
XColName.remove(YColName)
print('XColName = {}'.format(XColName))
print('YColName = {}'.format(YColName))
printLine()

X_train, X_test, Y_train , Y_test = train_test_split(diabetesDf[XColName], diabetesDf[YColName], test_size=0.2, random_state=42)

linRegModel = LinearRegression()
linRegModel.fit(X_train, Y_train)
p_targetLinRegModel = linRegModel.predict(X_test)
meanAbsError = mean_absolute_error(y_true=Y_test, y_pred=p_targetLinRegModel)
meanSqrError = mean_squared_error(y_true=Y_test, y_pred=p_targetLinRegModel)
r2Score = r2_score(y_true=Y_test, y_pred=p_targetLinRegModel)
print('LinearRegression Model Output :->')
print('Feature Name = {}'.format(linRegModel.feature_names_in_))
print('Coefficient = {}'.format(linRegModel.coef_.tolist()))
print('Intercept = {}'.format(linRegModel.intercept_))
print('Mean Absolure Error = {}'.format(meanAbsError))
print('Mean Squared Error = {}'.format(meanSqrError))
print('r2 Score = {}'.format(round(r2Score*100, 2)))
printLine()

#Linear Model trained with L1 prior as regularizer .It will add penalty to cost function which is new_cost = MSE + alpha * (|b1|+|b2|+..+|bm|) where bm are coefficients
lassoRegModel = Lasso(alpha=0.1)
lassoRegModel.fit(X_train, Y_train)
p_targetLassoRegModel = lassoRegModel.predict(X_test)
meanAbsError = mean_absolute_error(y_true=Y_test, y_pred=p_targetLassoRegModel)
meanSqrError = mean_squared_error(y_true=Y_test, y_pred=p_targetLassoRegModel)
r2Score = r2_score(y_true=Y_test, y_pred=p_targetLassoRegModel)
print('LassoRegression Model Output :->')
print('Feature Name = {}'.format(lassoRegModel.feature_names_in_))
print('Coefficient = {}'.format(lassoRegModel.coef_.tolist()))
print('Intercept = {}'.format(lassoRegModel.intercept_))
print('Mean Absolure Error = {}'.format(meanAbsError))
print('Mean Squared Error = {}'.format(meanSqrError))
print('r2 Score = {}'.format(round(r2Score*100, 2)))
printLine()

