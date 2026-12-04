from pandas import read_csv, DataFrame
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from seaborn import scatterplot
import matplotlib.pyplot as plt

def printLine():
    print('------------------------------------------------------------')

def modelPlotGraph(X, Y):
    linRegModel = LinearRegression()
    linRegModel.fit(carDf[XcolName], carDf[YcolName])
    testScore = linRegModel.score(carDf[XcolName], carDf[YcolName])
    carDf['p_value'] = linRegModel.predict(carDf[XcolName])
    print('LinearRegression Model Feature Name = {}'.format(XcolName))     
    print('LinearRegression Model Coefficient = {}'.format(linRegModel.coef_.tolist()))
    print('LinearRegression Model Intercept = {}'.format(linRegModel.intercept_))
    print('LinearRegression Model Score = {}'.format(testScore*100))
    printLine()
    scatterplot(data=carDf, x='Age_Years', y='Car_Price', label='Actual Data')
    plt.plot(carDf['Age_Years'].to_numpy(), carDf['p_value'].to_numpy(), label='Best fit line')
    plt.legend()
    plt.show()
    
    #Achieving polynomial regression in scikit-learn primarily involves transforming your input features into polynomial features 
    #and then applying a linear regression model to these transformed features.
    polyfetObj = PolynomialFeatures(degree=2) #Class to create ploynomial feature
    polyNewFet = polyfetObj.fit_transform(X) #Here it will create new polynomial features as per input degree. In general it will be x^0, X^1, X^2, ..., x^n, where n is degree 
    polynewFetDf = DataFrame(data=polyNewFet, columns=polyfetObj.get_feature_names_out())
    polynewFetDf.to_csv('carPolyFeature.csv', index=False)
    #Here Fit polyNewFet to LinearRegression() model
    linRegModel = LinearRegression()
    linRegModel.fit(polyNewFet, carDf[YcolName])
    testScore = linRegModel.score(polyNewFet, carDf[YcolName])
    carDf['p_value'] = linRegModel.predict(polyNewFet)
    print('LinearRegression Model Feature Name = {}'.format(polyfetObj.get_feature_names_out()))
    print('LinearRegression Model Coefficient With PolynomialFeatures = {}'.format(linRegModel.coef_.tolist()))
    #here we will get 3 coefficient as as input feature is one & polynomial degree is 2
    #General formula is no.of_coeff = (n + d)!/(n!*d!) , where n=no. of feature, d=no.of degree
    print('LinearRegression Model Intercept With PolynomialFeatures = {}'.format(linRegModel.intercept_))
    print('LinearRegression Model Score With PolynomialFeatures= {}'.format(testScore*100))
    printLine()
    scatterplot(data=carDf, x='Age_Years', y='Car_Price', label='Actual Data')
    plt.plot(carDf['Age_Years'].to_numpy(), carDf['p_value'].to_numpy(), label='Best fit line with polynomial')
    plt.legend()
    plt.show()
    
    
carDf = read_csv('car.csv')
printLine()
shape = carDf.shape
print('Shape of Dataframe = {0}'.format(shape))
printLine()
print(carDf.sample(10))
printLine()

YcolName = 'Car_Price'
XcolName = carDf.columns.tolist()
XcolName.remove(YcolName)

print('XcolName = {}'.format(XcolName))
print('YcolName = {}'.format(YcolName))
printLine()

modelPlotGraph(X=carDf[XcolName], Y=carDf[YcolName])
