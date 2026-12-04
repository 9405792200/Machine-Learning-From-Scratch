from pandas import read_csv, merge
from seaborn import countplot, kdeplot
import matplotlib.pyplot as plt

def printLine():
    print('----------------------------------------------------------------------')

def plotData(data, col):
    countplot(data=data, x=col)
    plt.show()

def plotkdeGraph(data, col, mostFreqVal):
    mostFreqOrigDf = data[(data[col] == mostFreqVal[0]) & (data['Ind']==False)]
    mostFreqDfImputed = data[data[col] == mostFreqVal[0]]
    kdeplot(data = mostFreqOrigDf, x = 'SalePrice', fill = True,label='Orignal')
    kdeplot(data = mostFreqDfImputed, x = 'SalePrice', fill = True, label = 'Imputation')
    plt.title(col)
    plt.legend()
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

garageQualModeVal=trainDf['GarageQual'].mode().tolist()   #Return most frequent value 
firePlaceQuModeVal=trainDf['FireplaceQu'].mode().tolist() #Return most frequent value 
print('GarageQual Mode Value = {0}'.format(garageQualModeVal))
print('FireplaceQu Mode Value = {0}'.format(firePlaceQuModeVal))
printLine()

#For columns 'GarageQual'
trainDf['Ind'] =  trainDf['GarageQual'].isnull()
plotData(trainDf, 'GarageQual')
trainDf['GarageQual'] = trainDf['GarageQual'].fillna(value=garageQualModeVal[0]) #fill missing value with most frequent value
plotData(trainDf, 'GarageQual')
plotkdeGraph(trainDf, 'GarageQual', garageQualModeVal)

#For columns 'FireplaceQu'
trainDf['Ind'] =  trainDf['FireplaceQu'].isnull()
plotData(trainDf, 'FireplaceQu') 
trainDf['FireplaceQu'] = trainDf['FireplaceQu'].fillna(value = firePlaceQuModeVal[0]) #fill missing value with most frequent value
plotData(trainDf, 'FireplaceQu') 
plotkdeGraph(trainDf, 'FireplaceQu', firePlaceQuModeVal)
#Note - For columns 'FireplaceQu' change in distribution is more, hence not good to fill missing values with most frequent value