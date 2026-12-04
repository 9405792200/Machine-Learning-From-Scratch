from pandas import read_csv
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LogisticRegression
from seaborn import kdeplot, boxplot
import matplotlib.pyplot as plt

def printLine():
    print('------------------------------------------------------------------------------------------')

def plotkdeGraph(data):
    orignalDf = data[data['missingindicator_Age'] == 0]
    
    kdeplot(data = orignalDf, x = 'Age', fill=True, label='Orignal Data')
    kdeplot(data = data, x = 'Age', fill=True, label='IterativeImputer Data')
    kdeplot(data = data, x = 'Age_ImpMean', fill=True, label='Mean Imputed Data')
    kdeplot(data = data, x = 'Age_ImpMedian', fill=True, label='Median Imputed Data')
    kdeplot(data = data, x = 'Age_ImpKNN', fill=True, label='KNN Imputed Data')
    plt.legend()
    plt.show()
    
    plt.subplot(1,5,1)
    boxplot(data = orignalDf, y = 'Age')
    plt.title('Orignal Age')
    plt.subplot(1,5,2)
    boxplot(data = data, y = 'Age')
    plt.title('IterativeImputer Age')    
    plt.subplot(1,5,3)
    boxplot(data = data, y = 'Age_ImpMean')
    plt.title('Mean Imputed Age')
    plt.subplot(1,5,4)
    boxplot(data = data, y = 'Age_ImpMedian')
    plt.title('Median Imputed Age')
    plt.subplot(1,5,5)
    boxplot(data = data, y = 'Age_ImpKNN')
    plt.title('KNN Imputed Age')
    plt.show()    

def modelPerformance(data):
    X = data[['Pclass','Age_ImpMean','Fare']]
    Y = data['Survived']    
    scoreList = cross_val_score(estimator = LogisticRegression(), X = X, y = Y, cv = 12)
    print('LogisticRegression() Model Score With Mean Imputation = {0}'.format(sum(scoreList)/len(scoreList)*100))
    
    X = data[['Pclass','Age_ImpMedian','Fare']]
    Y = data['Survived']    
    scoreList = cross_val_score(estimator = LogisticRegression(), X = X, y = Y, cv = 12)
    print('LogisticRegression() Model Score With Median Imputation = {0}'.format(sum(scoreList)/len(scoreList)*100))
    
    X = data[['Pclass','Age_ImpKNN','Fare']]
    Y = data['Survived']    
    scoreList = cross_val_score(estimator = LogisticRegression(), X = X, y = Y, cv = 12)
    print('LogisticRegression() Model Score With KNN Imputation = {0}'.format(sum(scoreList)/len(scoreList)*100))
    
    X = data[['Pclass','Age','Fare']]
    Y = data['Survived']    
    scoreList = cross_val_score(estimator = LogisticRegression(), X = X, y = Y, cv = 12)
    print('LogisticRegression() Model Score With Iterative Imputation = {0}'.format(sum(scoreList)/len(scoreList)*100))    
    
trainDf = read_csv('train.csv', usecols=['Age','Pclass','Fare','Survived'])
print('Random Sample :->')
print("Shape of trainndf = {0}".format(trainDf.sample(10)))
printLine()

print(trainDf.shape)
printLine()

nullInfo = trainDf.isnull().sum().reset_index()
nullInfo.columns = ['Col Name','Count']
print('Null Information :->')
print(nullInfo)
printLine()

simImpObj = SimpleImputer(strategy='mean')
trainDf['Age_ImpMean'] = simImpObj.fit_transform(trainDf[['Age']])

simImpObj = SimpleImputer(strategy='median')
trainDf['Age_ImpMedian'] = simImpObj.fit_transform(trainDf[['Age']])

knnObj = KNNImputer(n_neighbors=3, weights='uniform')
knnImpData = knnObj.fit_transform(trainDf[['Pclass','Age','Fare']])
trainDf['Age_ImpKNN'] = knnImpData[:,1]

#Multivariate imputer that estimates each feature from all the others.
#A strategy for imputing missing values by modeling each feature with missing values as a function of other features in a round-robin fashion.
iterImpObj = IterativeImputer(max_iter=10, add_indicator=True)
trainDf[iterImpObj.get_feature_names_out()] = iterImpObj.fit_transform(trainDf[['Pclass','Age','Fare']])

print('Random Sample :->')
print(trainDf.sample(10))
printLine()

plotkdeGraph(trainDf)
modelPerformance(trainDf)
printLine()