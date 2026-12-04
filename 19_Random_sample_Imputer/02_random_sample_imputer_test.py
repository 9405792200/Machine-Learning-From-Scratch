from pandas import read_csv
from numpy import nan
from seaborn import kdeplot, boxplot, countplot
import matplotlib.pyplot as plt 

def printLine():
    print('----------------------------------------------------------------')

#To check data distribution for numerical columns  
def plotKdeBoxGraph(data, orgColName, impColName):
    kdeplot(data = data , x = orgColName, fill = True, label='Oginal Data')
    kdeplot(data = data , x = impColName, fill=True, label='Imputed Data')  
    plt.legend()    
    plt.show()
    
    plt.subplot(1,2 ,1)
    boxplot(data = data , y = orgColName)
    plt.subplot(1,2 ,2)
    boxplot(data = data , y = impColName)     
    plt.show()

#To check countplot for categorical data 
def plotCountPlot(data, orgColName, impColName):
    plt.subplot(1,2 ,1)
    countplot(data = data , x = orgColName)
    plt.subplot(1,2 ,2)
    countplot(data = data , x = impColName)     
    plt.show()

trainDf = read_csv('train.csv', usecols=['Age','Fare','Embarked','Survived'])
print(trainDf.sample(10))
printLine()

nullInfo = trainDf.isnull().sum().reset_index()
nullInfo.columns = ['col Name','count']
print(nullInfo)
printLine()

#Imputation for age numerical columns 
trainDf['Age_Imp'] = trainDf['Age']
sampleCount = nullInfo[nullInfo['col Name'] == 'Age']['count'].tolist() #To get null value count for column 'Age'
randomAgeSamp = trainDf['Age'].dropna().sample(n = sampleCount[0]).tolist() #To get randome value of age use sample() function 
trainDf['Age_Imp'] = trainDf['Age'].replace({nan : randomAgeSamp})

#Imputation for Embarked categorical columns 
trainDf['Embarked_Imp'] = trainDf['Embarked']
sampleCount = nullInfo[nullInfo['col Name'] == 'Embarked']['count'].tolist() #To get null value count from column 'Embarked'
randomEmbSamp = trainDf['Embarked'].dropna().sample(n = sampleCount[0]).tolist() #To get randome value of Embarked use sample() function
trainDf['Embarked_Imp'] = trainDf['Embarked'].replace({nan : randomEmbSamp})

trainDf.to_csv('train_imputed.csv',index=False)

nullInfo = trainDf.isnull().sum().reset_index()
nullInfo.columns = ['col Name','count']
print(nullInfo)
printLine()

print(trainDf.sample(10))
printLine()

print('Value Counts For Embarked Before Imputation:-> ')
embValCount = trainDf['Embarked'].value_counts().reset_index()
print(embValCount)
print('Value Counts For Embarked After Imputation:-> ')
embValCount = trainDf['Embarked_Imp'].value_counts().reset_index()
print(embValCount)
printLine()

plotKdeBoxGraph(trainDf, 'Age', 'Age_Imp') 
plotCountPlot(trainDf, 'Embarked', 'Embarked_Imp')
