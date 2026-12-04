from pandas import read_csv
from sklearn.impute import SimpleImputer
from seaborn import kdeplot, boxplot
import matplotlib.pyplot as plt

def printLine():
    print('-------------------------------------------------------------------------------------------------------------------')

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

nullInfo = (titanicDf.isnull().mean()*100).reset_index()
nullInfo.columns = ['colName','MissPercentage']
print(nullInfo)
printLine()

Q1Age = titanicDf['Age'].quantile(q=0.25)
Q3Age = titanicDf['Age'].quantile(q=0.75)
IQRAge = Q3Age - Q1Age
ageStartDisVal =  1.5 * IQRAge - Q1Age
ageEndDisVal   =  1.5 * IQRAge + Q3Age
print('Start Value of Distribution = {0}'.format(ageStartDisVal))
print('End Value of Distribution = {0}'.format(ageEndDisVal))
print('Age IQR = {0}'.format(IQRAge))
printLine()

Q1Fare = titanicDf['Fare'].quantile(q=0.25)
Q3Fare = titanicDf['Fare'].quantile(q=0.75)
IQRFare = Q3Fare - Q1Fare
fareStartDisVal =  1.5 * IQRFare - Q1Fare
fareEndDisVal   =  1.5 * IQRFare + Q3Fare
print('Start Value of Distribution = {0}'.format(fareStartDisVal))
print('End Value of Distribution = {0}'.format(fareEndDisVal))
print('Fare IQR = {0}'.format(IQRFare))
printLine()

ageObj = SimpleImputer(strategy = 'constant', fill_value = ageStartDisVal)
titanicDf['Age_start'] = ageObj.fit_transform(titanicDf[['Age']])
ageObj = SimpleImputer(strategy = 'constant', fill_value = ageEndDisVal)
titanicDf['Age_end'] = ageObj.fit_transform(titanicDf[['Age']])

fareObj = SimpleImputer(strategy = 'constant', fill_value = fareStartDisVal)
titanicDf['Fare_start'] = fareObj.fit_transform(titanicDf[['Fare']])
fareObj = SimpleImputer(strategy = 'constant', fill_value = fareEndDisVal)
titanicDf['Fare_end'] = fareObj.fit_transform(titanicDf[['Fare']])

print(titanicDf.sample(10))
printLine()

print(titanicDf.corr())
printLine()

plotDistribution(titanicDf, ['Age','Age_start','Age_end'])
plotDistribution(titanicDf, ['Fare','Fare_start','Fare_end'])