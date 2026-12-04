from pandas import read_csv
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from seaborn import scatterplot
import matplotlib.pyplot as plt

def printLine():
    print('---------------------------------------------------')

placementDf = read_csv('placement.csv')
printLine()
shape = placementDf.shape
print('Shape of Dataframe = {}'.format(shape))
printLine()
print('Sample Dataframe :->')
print(placementDf.sample(10))
printLine()

YColName = 'package'
XColName = placementDf.columns.tolist()
XColName.remove(YColName)
print('XColName = {}'.format(XColName))
print('YColName = {}'.format(YColName))
printLine()

X_train, X_test, Y_train, Y_test = train_test_split(placementDf[XColName], placementDf[YColName])

#------------------------ Code for linear Regression --------------------------------------------------
linregModel = LinearRegression()
linregModel.fit(X_train, Y_train)
Y_linregPredict = linregModel.predict(placementDf[XColName])
meanAbsError = mean_absolute_error(y_true=placementDf[YColName], y_pred=Y_linregPredict)
meanSqrError = mean_squared_error(y_true=placementDf[YColName], y_pred=Y_linregPredict)
r2score = r2_score(y_true=placementDf[YColName], y_pred=Y_linregPredict)
print('LinearRegression Model Output :->')
print('Feature Name = {}'.format(linregModel.feature_names_in_))
print('Coefficient = {}'.format(linregModel.coef_.tolist()))
print('Intercept = {}'.format(linregModel.intercept_))
print('Mean Absolure Error = {}'.format(meanAbsError))
print('Mean Squared Error = {}'.format(meanSqrError))
print('r2 Score = {}'.format(r2score*100))
printLine()

scatterplot(data=placementDf, x='cgpa', y='package', label='original Data', marker='*')
plt.plot(placementDf['cgpa'].to_numpy(), Y_linregPredict, label='Linear Reg Line')
plt.title('LinearRegression R2 score {}'.format(round(r2score*100, 2)))
plt.legend()
plt.show()
#------------------------ Code for Ridge Regression --------------------------------------------------
alphas = [1, 100, 2000, 3000] #This are different lambda values to add penalty in MSE cost function 
plotCount = 0;
for LAMBDA in alphas:   
    #Ridge() model solves a regression model where the loss function is the linear least squares function and regularization is given by the l2-norm
    ridregModel = Ridge(alpha=LAMBDA)     
    ridregModel.fit(X_train, Y_train)
    Y_ridregPredict = ridregModel.predict(placementDf[XColName])
    meanAbsError = mean_absolute_error(y_true=placementDf[YColName], y_pred=Y_ridregPredict)
    meanSqrError = mean_squared_error(y_true=placementDf[YColName], y_pred=Y_ridregPredict)
    r2score = r2_score(y_true=placementDf[YColName], y_pred=Y_ridregPredict)
    print('Ridge Model Output With Lambda {}:->'.format(LAMBDA))
    print('Feature Name = {}'.format(ridregModel.feature_names_in_))
    print('Coefficient = {}'.format(ridregModel.coef_.tolist()))
    print('Intercept = {}'.format(ridregModel.intercept_))
    print('Mean Absolure Error = {}'.format(meanAbsError))
    print('Mean Squared Error = {}'.format(meanSqrError))
    print('r2 Score = {}'.format(r2score*100))
    printLine()
    plotCount = plotCount + 1;
    plt.subplot(len(alphas)//2, len(alphas)//2, plotCount)
    scatterplot(data=placementDf, x='cgpa', y='package', label='original Data', marker='*')
    plt.plot(placementDf['cgpa'].to_numpy(), Y_ridregPredict, label='Ridge line alpha {}'.format(LAMBDA))
    plt.title('Ridge Reg alpha={} R2 score={}'.format(LAMBDA,round(r2score*100, 2)))
    plt.legend()

plt.show()