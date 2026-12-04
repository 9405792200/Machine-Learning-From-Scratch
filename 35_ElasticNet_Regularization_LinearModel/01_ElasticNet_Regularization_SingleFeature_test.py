from pandas import read_csv
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression,ElasticNet
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from seaborn import scatterplot
import matplotlib.pyplot as plt

def printLine():
    print('----------------------------------------')

placementDf = read_csv('placement.csv')
shape = placementDf.shape
printLine()
print('Shape of DataFrame = {}'.format(shape))
printLine()
print('Sample DataFrame :->')
print(placementDf.sample(10))
printLine()

YColName = 'package'
XColName=placementDf.columns.tolist()
XColName.remove(YColName)
print('XColName = {}'.format(XColName))
print('YColName = {}'.format(YColName))
printLine()

X_train, X_test, Y_train, Y_test = train_test_split(placementDf[XColName], placementDf[YColName], test_size=0.2, random_state=42)

#------------------------ Code for linear Regression --------------------------------------------------
linRegModel = LinearRegression()
linRegModel.fit(X_train, Y_train)
p_packagelinRegModel = linRegModel.predict(placementDf[XColName])
meanAbsError = mean_absolute_error(y_true=Y_test, y_pred=linRegModel.predict(X_test))
meanSqrError = mean_squared_error (y_true=Y_test, y_pred=linRegModel.predict(X_test))
r2score = r2_score(y_true=Y_test, y_pred=linRegModel.predict(X_test))
print('LinearRegression Model Output :->')
print('Feature Name = {}'.format(linRegModel.feature_names_in_))
print('Coefficient = {}'.format(linRegModel.coef_.tolist()))
print('Intercept = {}'.format(linRegModel.intercept_))
print('Mean Absolure Error = {}'.format(meanAbsError))
print('Mean Squared Error = {}'.format(meanSqrError))
print('r2 Score = {}'.format(r2score*100))
printLine()

scatterplot(data=placementDf, x='cgpa', y='package', marker='*', label='Original Data')
plt.plot(placementDf['cgpa'].to_numpy(), p_packagelinRegModel, label='Lin Reg Best Fit Line')
plt.title('LinearRegression r2_score={}'.format(round(r2score*100, 2)))
plt.legend()
plt.show()

#------------------------ Code for ElasticNet Regression --------------------------------------------------
alphas = [0.01, 0.1, 10, 20] #This are different lambda values to add penalty in MSE cost function 
subPlotCount = 0
for lambdas in alphas:
    #Linear regression with combined L1 and L2 priors as regularizer.
    elasticNetRegModel = ElasticNet(alpha=lambdas, l1_ratio=0.5)#here l1_ratio maintain ratio between Ridge(50%) & Lasso(50%) Regression
    elasticNetRegModel.fit(X_train, Y_train)
    p_packageElaRegModel = elasticNetRegModel.predict(placementDf[XColName])
    meanAbsError = mean_absolute_error(y_true=Y_test, y_pred=elasticNetRegModel.predict(X_test))
    meanSqrError = mean_squared_error(y_true=Y_test, y_pred=elasticNetRegModel.predict(X_test))
    r2score=r2_score(y_true=Y_test, y_pred=elasticNetRegModel.predict(X_test))
    print('ElasticNet Model Output With Lambda {}:->'.format(lambdas))
    print('Feature Name = {}'.format(elasticNetRegModel.feature_names_in_))
    print('Coefficient = {}'.format(elasticNetRegModel.coef_.tolist()))
    print('Intercept = {}'.format(elasticNetRegModel.intercept_))
    print('Mean Absolure Error = {}'.format(meanAbsError))
    print('Mean Squared Error = {}'.format(meanSqrError))
    print('r2 Score = {}'.format(r2score*100))
    printLine()
    subPlotCount = subPlotCount + 1
    plt.subplot(len(alphas)//2, len(alphas)//2, subPlotCount)    
    scatterplot(data=placementDf, x='cgpa', y='package', marker='*', label='Original Data')
    plt.plot(placementDf['cgpa'].to_numpy(), p_packageElaRegModel, label='ElasticNet line alpha {}'.format(lambdas))
    plt.title('ElasticNet Reg r2_score={}'.format(round(r2score*100, 2)))
    plt.legend()
    
plt.show()