from pandas import read_csv, merge
from seaborn import countplot, kdeplot
from sklearn.impute import SimpleImputer
import matplotlib.pyplot as plt

def printLine():
    print('----------------------------------------------------------------------')

def plotData(data, col):
    countplot(data=data, x=col)
    plt.show()

def plotkdeGraph(data, col):    
    kdeplot(data = data, x = 'SalePrice', fill = True, hue = col)    
    plt.title(col)    
    plt.show()

trainDf = read_csv('train.csv', usecols=['GarageQual','FireplaceQu','SalePrice'])
print(trainDf.sample(10))
printLine()

trainDf.info()
printLine()

nullInfo = trainDf.isnull().sum().reset_index()
nullInfo.columns = ['Col Name','Count']

nullPerInfo = (trainDf.isnull().mean()*100).reset_index()
nullPerInfo.columns = ['Col Name','Percentage']

nullInfo = merge(nullInfo, nullPerInfo)
print('Null Data Info:->')
print(nullInfo)
printLine()

print('Value count for GarageQual:-> ')
generalDf = trainDf['GarageQual'].value_counts().reset_index()
print(generalDf)
printLine()

print('value count for FireplaceQu:-> ')
firePlaceDf = trainDf['FireplaceQu'].value_counts().reset_index()
print(firePlaceDf)
printLine()

#For columns 'GarageQual'
plotData(trainDf, 'GarageQual')
plotkdeGraph(trainDf, 'GarageQual')
trainDf[['GarageQual']] = SimpleImputer(strategy='constant', fill_value = 'Missing').fit_transform(trainDf[['GarageQual']]) #fill missing value with string 'Missing' 
plotData(trainDf, 'GarageQual')
plotkdeGraph(trainDf, 'GarageQual')

#For columns 'FireplaceQu'
plotData(trainDf, 'FireplaceQu') 
plotkdeGraph(trainDf, 'FireplaceQu')
trainDf[['FireplaceQu']] = SimpleImputer(strategy='constant', fill_value = 'Missing').fit_transform(trainDf[['FireplaceQu']]) #fill missing value with string 'Missing' 
plotData(trainDf, 'FireplaceQu') 
plotkdeGraph(trainDf, 'FireplaceQu')
