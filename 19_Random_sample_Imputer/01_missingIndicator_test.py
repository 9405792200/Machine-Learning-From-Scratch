from pandas import read_csv, DataFrame, concat
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OrdinalEncoder

def modelPerformance(data):    
    X = data[['Age','Fare','Embarked']]
    Y = data['Survived'] 
    
    scoreList = cross_val_score(estimator = LogisticRegression(), X = X, y = Y, cv = 10)
    print('LogisticRegression() Model Score Without Missing Value Indicator = {0}'.format(sum(scoreList)/len(scoreList)*100))
    
    X = data[['Age','Fare','Embarked','missingindicator_Age','missingindicator_Embarked']]
    Y = data['Survived']
    scoreList = cross_val_score(estimator = LogisticRegression(), X = X, y = Y, cv = 10)
    print('LogisticRegression() Model Score With Missing Value Indicator = {0}'.format(sum(scoreList)/len(scoreList)*100))
    
def printLine():
    print('---------------------------------------------------------------------------------------------')
    
trainDf = read_csv('train.csv', usecols=['Age','Fare','Embarked','Survived'])
print(trainDf.sample(10))
printLine()

print('Orignal Data Null Information :->')
nullInfo = trainDf.isnull().sum().reset_index()
nullInfo.columns = ['col Name','count']
print(nullInfo)
printLine()

missIndicatorObj = MissingIndicator(features='all') #Binary indicators for missing values.
missIndData = missIndicatorObj.fit_transform(trainDf[['Age','Embarked']]) 
missingDf = DataFrame(data = missIndData, columns = missIndicatorObj.get_feature_names_out())
trainDf = concat(objs=[trainDf, missingDf], axis = 1)

simImpObj = SimpleImputer(strategy='mean', add_indicator=True)
trainDf['Age'] = simImpObj.fit_transform(trainDf[['Age']]) #Replace Null values of Age & Fare columns with mean value
simImpObj = SimpleImputer(strategy='most_frequent')
trainDf[['Embarked']] = simImpObj.fit_transform(trainDf[['Embarked']]) #Replace Null Values of Embarked columns with most_frequent value

ordEncObj = OrdinalEncoder(categories=[['C','Q','S']]) #On Embarked columns use OrdinalEncoder()
trainDf[['Embarked']] = ordEncObj.fit_transform(trainDf[['Embarked']])

print('Imputed Data Null Information :->')
nullInfo = trainDf.isnull().sum().reset_index()
nullInfo.columns = ['col Name','count']
print(nullInfo)
printLine()

print(trainDf.sample(10))
printLine()

modelPerformance(trainDf)
printLine()