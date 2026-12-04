from pandas import read_csv, DataFrame, concat
from sklearn.impute import SimpleImputer
from seaborn import kdeplot, boxplot
import matplotlib.pyplot as plt

def printLine():
    print('--------------------------------------------------------------------------------')

def plotDistribution(data, colNames):
    for col in colNames:
        kdeplot(data=data, x = col, fill=True, label=col)     
    plt.legend()
    plt.show()    
    
    index = 0
    for col in colNames:
        index = index + 1
        plt.subplot(1,3,index)
        boxplot(data = data, y = col)
    plt.show()

titanicDf = read_csv('titanic_toy.csv')
print(titanicDf.sample(10))
printLine()

nullInfo = titanicDf.isnull().sum().reset_index()
nullInfo.columns = ['colName','MissCount']
print(nullInfo)
printLine()

simImpObj = SimpleImputer(strategy='mean')
ageFareArray = simImpObj.fit_transform(titanicDf[['Age','Fare']])
ageFareMeanDf  = DataFrame(data = ageFareArray, columns=['Age_mean','Fare_mean'])

simImpObj = SimpleImputer(strategy='median')
ageFareArray = simImpObj.fit_transform(titanicDf[['Age','Fare']])
ageFareMedianDf  = DataFrame(data = ageFareArray, columns=['Age_median','Fare_median'])

titanicDf = concat(objs = [titanicDf, ageFareMeanDf, ageFareMedianDf], axis = 1)

print(titanicDf.sample(10))
printLine()

print(titanicDf.corr())
printLine()

plotDistribution(titanicDf, ['Age','Age_mean','Age_median'])
plotDistribution(titanicDf, ['Fare','Fare_mean','Fare_median'])