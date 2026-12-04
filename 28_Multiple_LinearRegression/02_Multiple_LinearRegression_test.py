from pandas import read_csv
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, root_mean_squared_error
from plotly.express import scatter_3d

def printLine():
    print('--------------------------------------')

homepriceDf = read_csv('homeprices.csv')
homepriceDfShape = homepriceDf.shape
print(homepriceDfShape)
printLine()
print(homepriceDf.sample(3))
printLine()

nullInfo = homepriceDf.isnull().sum().reset_index()
nullInfo.columns = ['Col Name','Count']
print(nullInfo)
printLine()

XColName = ['area','age']
YColName = 'price'

linRegObj = LinearRegression() #To create LinearRegression() object
linRegObj.fit(homepriceDf[XColName], homepriceDf[YColName]) #To train model, here it will calculate coefficients & Y_intercept
p_price = linRegObj.predict(homepriceDf[XColName])
homepriceDf['p_price'] = p_price

print(homepriceDf.sample(3))
printLine()

slope_m = linRegObj.coef_ #It will return coefficients of features
y_intercept = linRegObj.intercept_ #It will return Y intercept when x=0
print('Feature Names = {0}'.format(linRegObj.feature_names_in_))
print('coefficients of features = {0}'.format(slope_m))
print('Y intercept = {0}'.format(y_intercept))
print('Model Score = {0} %'.format(linRegObj.score(homepriceDf[XColName], homepriceDf[YColName])*100))
printLine()

fig = scatter_3d(homepriceDf, x='area', y='age', z='price') #To plot 3D Scatter plot using library plotly
fig.show()

#--------------------------- Regression Metrics for Error calculation -------------------------------------------- 
lossError = mean_absolute_error(y_true=homepriceDf['price'], y_pred=p_price) #To get mean absolute error,here unit will be in lakh as my target variable is in lakh  
print('Mean Absolute Error = {0}'.format(lossError))
lossError = mean_squared_error(y_true=homepriceDf['price'],  y_pred=p_price) #To get mean squared error, here unit will be lakh^2 as my target variable is in lakh
print('Mean Squared Error = {0} Unit^2'.format(lossError))  
lossError = root_mean_squared_error(y_true=homepriceDf['price'],  y_pred=p_price) #To get root mean squared error, here unit will be lakh as my target variable is in lakh
print('Root Mean Squared Error = {0}'.format(lossError)) 
r2Score = r2_score(y_true=homepriceDf['price'], y_pred=p_price) #To get r2Score
print('R2 Score = {0}'.format(r2Score)) 
#To get adjusted r2 score, there is no inbuilt method
n = homepriceDfShape[0]
k = homepriceDfShape[1] - 1
adjusted_r2score = 1 - ((1 - r2Score)*(n - 1)/(n - 1 - k))
print('Adjusted R2 Score = {0}'.format(adjusted_r2score))
printLine()