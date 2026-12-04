from pandas import read_csv, merge
from seaborn import countplot, kdeplot
from sklearn.impute import SimpleImputer
import matplotlib.pyplot as plt

def printLine():
    print('----------------------------------------------------------------------')

def plotData(data, col):
    countplot(data=data, x=col)
    plt.show()

def plotkdeGraph(data, col, mostFreqVal, IndCol):
    mostFreqOrigDf = data[(data[col] == mostFreqVal) & (data[IndCol]==False)]
    mostFreqDfImputed = data[data[col] == mostFreqVal]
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

trainDf['Gen_Ind'] =  trainDf['GarageQual'].isnull()
trainDf['Fire_Ind'] =  trainDf['FireplaceQu'].isnull()

print('Before Imputation countplot :-> ')
plotData(trainDf, 'GarageQual')
plotData(trainDf, 'FireplaceQu') 

simImpObj = SimpleImputer(strategy='most_frequent')
trainDf[['GarageQual','FireplaceQu']] = simImpObj.fit_transform(trainDf[['GarageQual','FireplaceQu']])
print('Most Freq Value = {0}'.format(simImpObj.statistics_))
printLine()

#For columns 'GarageQual'
plotData(trainDf, 'GarageQual')
plotkdeGraph(trainDf, 'GarageQual', simImpObj.statistics_[0], 'Gen_Ind')

#For columns 'FireplaceQu' 
plotData(trainDf, 'FireplaceQu') 
plotkdeGraph(trainDf, 'FireplaceQu', simImpObj.statistics_[1], 'Fire_Ind')
#Note - For columns 'FireplaceQu' change in distribution is more, hence not good to fill missing values with most frequent value