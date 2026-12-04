from pandas import read_csv
from sklearn.linear_model import LinearRegression 
from seaborn import scatterplot
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, root_mean_squared_error                                                                     
import matplotlib.pyplot as plt

def printLine():
    print('------------------------------------------------')
    
placementDf = read_csv('placement.csv')   
print('Shape of DataFrame = {0}'.format(placementDf.shape))
printLine()
print(placementDf.sample(10))
printLine() 

linRegObj = LinearRegression() #To create LinearRegression object
linRegObj.fit(placementDf[['cgpa']], placementDf['package']) #Fit data to model, here it will calculate slope (m) & Y_intercept (b) 
precdictPkg = linRegObj.predict(placementDf[['cgpa']]) #predict value for input 'cgpa'
placementDf['p_package'] = precdictPkg

print(placementDf.sample(10))
printLine()

slope_m = linRegObj.coef_ #It will return slope of line
y_intercept = linRegObj.intercept_ #It will return Y intercept when x=0
print('Slope of line = {0}'.format(slope_m))
print('Y intercept = {0}'.format(y_intercept))
print('Model Score = {0} %'.format(linRegObj.score(placementDf[['cgpa']], placementDf['package'])*100))
printLine()

scatterplot(data=placementDf, x='cgpa', y='package', label='Original Data')
plt.plot(placementDf['cgpa'].to_numpy(), placementDf['p_package'].to_numpy(),linestyle='dashed', color='red', label='Best fit line')
plt.legend()
plt.show()

#--------------------------- Regression Metrics for Error calculation -------------------------------------------- 
lossError = mean_absolute_error(y_true=placementDf['package'], y_pred=precdictPkg) #To get mean absolute error,here unit will be LPA as my target variable is in LPA  
print('Mean Absolute Error = {0} LPA'.format(lossError))
lossError = mean_squared_error(y_true=placementDf['package'], y_pred=precdictPkg) #To get mean squared error, here unit will be LPA^2 as my target variable is in LPA  
print('Mean Squared Error = {0} LPA^2'.format(lossError))
lossError = root_mean_squared_error(y_true=placementDf['package'], y_pred=precdictPkg) #To get root mean squared error, here unit will be LPA as my target variable is in LPA  
print('Root Mean Squared Error = {0} LPA'.format(lossError))
r2Score = r2_score(y_true=placementDf['package'], y_pred=precdictPkg) #To get r2_score  
print('R2 Score = {0}'.format(r2Score))
#To get adjusted r2 score, there is no inbuilt method
n = placementDf.shape[0]
k = placementDf.shape[1] - 1 
adjusted_r2Score = 1 - ((1 - r2Score) * (n - 1)/(n - 1 - k))
print('Adjusted R2 Score = {0}'.format(adjusted_r2Score))
printLine()