from pandas import read_csv, DataFrame
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures

def printLine():
    print('---------------------------------------------------------')

def modelPlotGraph(carDf):
    X=carDf[XcolName];
    Y=carDf[YcolName]
    linRegModel = LinearRegression()
    linRegModel.fit(X, Y)
    testScore = linRegModel.score(X, Y)     
    print('LinearRegression Model Feature Name = {}'.format(XcolName))     
    print('LinearRegression Model Coefficient = {}'.format(linRegModel.coef_.tolist()))
    print('LinearRegression Model Intercept = {}'.format(linRegModel.intercept_))
    print('LinearRegression Model Score = {}'.format(testScore*100))
    printLine()

    polyFeaObj = PolynomialFeatures(degree=3) #Used to create polynomial feature 
    newPolyFea = polyFeaObj.fit_transform(X)
    newPolyFeaDf = DataFrame(data=newPolyFea, columns=polyFeaObj.get_feature_names_out())
    newPolyFeaDf.to_csv('carPoly.csv',index=False)
    #Fit newPolyFea to LinearRegression() model
    linRegModel = LinearRegression()
    linRegModel.fit(newPolyFea, Y)
    testScore = linRegModel.score(newPolyFea, Y)     
    print('LinearRegression Model Feature Name After PolynomialFeatures= {}'.format(polyFeaObj.get_feature_names_out().tolist()))     
    print('LinearRegression Model Coefficient After PolynomialFeatures = {}'.format(linRegModel.coef_.tolist()))
    print('LinearRegression Model Intercept After PolynomialFeatures = {}'.format(linRegModel.intercept_))
    print('LinearRegression Model Score After PolynomialFeatures = {}'.format(testScore*100))
    printLine()    
    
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

modelPlotGraph(carDf)