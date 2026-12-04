from pandas import read_csv
from seaborn import kdeplot, boxplot
import matplotlib.pyplot as plt

def printLine():
    print('--------------------------------------------------------------------------')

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

meanAge = titanicDf['Age'].mean()
print('Mean Age = {0}'.format(meanAge))
titanicDf['Age_mean'] = titanicDf['Age'].fillna(value = meanAge)
printLine()

meanFare = titanicDf['Fare'].mean()
print('Mean Fare = {0}'.format(meanFare))
titanicDf['Fare_mean'] = titanicDf['Fare'].fillna(value = meanFare)
printLine()

medianAge = titanicDf['Age'].median()
print('Median Age = {0}'.format(medianAge))
titanicDf['Age_median'] = titanicDf['Age'].fillna(value = medianAge)
printLine()

medianFare = titanicDf['Fare'].median()
print('Median Fare = {0}'.format(medianFare))
titanicDf['Fare_median'] = titanicDf['Fare'].fillna(value = medianFare)
printLine()

print(titanicDf.sample(10))
printLine()

print(titanicDf.corr())
printLine()

plotDistribution(titanicDf, ['Age','Age_mean','Age_median'])
plotDistribution(titanicDf, ['Fare','Fare_mean','Fare_median'])