from pandas import read_csv 
from sklearn.impute import KNNImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

def printLine():
	print('------------------------------------------------------------------------------------------------')

def decodeFamilySize(num):
    result = 0
    if num == 1:
        result = 0 #Alone
    elif num > 1 & num <= 4:
        result = 1 #Small Family
    else: 
        result = 2 #Large family    
    return result    

def modelPerformance(data, featureColName, targetColName):
    X = data[featureColName]
    Y = data[targetColName]
    
    modelScore = cross_val_score(estimator=LogisticRegression(), X=X, y=Y, cv=15)
    print('Model LogisticRegression() Score = {0}'.format(sum(modelScore)/len(modelScore)*100))

trainDf = read_csv('train.csv', usecols=['Pclass','Age','SibSp','Parch','Fare','Survived'])
print('DataFrame Shape = {0}'.format(trainDf.shape))
printLine()
print(trainDf.sample(10))
printLine()

print('Null Data Information :->')
nullInfo = trainDf.isnull().sum().reset_index()
nullInfo.columns = ['Col Name','Count']
nullPer = (trainDf.isnull().mean()*100).reset_index()
nullPer.columns = ['Col Name','Percentage']
nullInfo = nullInfo.merge(right=nullPer)
print(nullInfo)
printLine()

#Feature construction 
trainDf['family_size'] = trainDf['SibSp'] + trainDf['Parch'] + 1 
trainDf['family_type'] = trainDf['family_size'].apply(func=decodeFamilySize) #here call function decodeFamilySize() to decode family_size as 'Alone','Small Family','Large Family'

knnImpObj = KNNImputer(n_neighbors=4) #To impute 'Age' column, here we are using multivariate KNNImputer()
trainDf[['Pclass','Age','SibSp','Parch','Fare']] = knnImpObj.fit_transform(trainDf[['Pclass','Age','SibSp','Parch','Fare']])

print('Null Data Information After Impute :->')
nullInfo = trainDf.isnull().sum().reset_index()
nullInfo.columns = ['Col Name','Count']
nullPer = (trainDf.isnull().mean()*100).reset_index()
nullPer.columns = ['Col Name','Percentage']
nullInfo = nullInfo.merge(right=nullPer)
print(nullInfo)
printLine()

print('Model Score On Original Data :->')
modelPerformance(data=trainDf, featureColName=['Pclass','Age','SibSp','Parch','Fare'], targetColName='Survived')
print('Model Score On Feature Construciton Data :->')
modelPerformance(data=trainDf, featureColName=['Pclass','Age','family_type','Fare'], targetColName='Survived')
printLine()

print(trainDf.sample(10))
printLine()