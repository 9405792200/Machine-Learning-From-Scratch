from pandas import read_csv
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import FunctionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import cross_val_score
from seaborn import kdeplot
from scipy.stats import probplot
from numpy import log1p
import matplotlib.pyplot as plt


def printLine():
    print('---------------------------------------------------------------------------------------------------')

def trainTestModel(X, Y):    
    logRegScore = cross_val_score(estimator=LogisticRegression(), X=X, y=Y, cv=10, scoring='accuracy')
    print('LogisticRegression() Score = {0}'.format(sum(logRegScore)/len(logRegScore) * 100))    
    decTreeClsScore = cross_val_score(estimator=DecisionTreeClassifier(), X=X, y=Y, cv=10, scoring='accuracy')       
    print('DecisionTreeClassifier() Score = {0}'.format(sum(decTreeClsScore)/len(decTreeClsScore) * 100))    
    printLine()
    
titanicDf = read_csv('train.csv',usecols=['Age','Fare','Survived'])
print(titanicDf.sample(10))
printLine()
nullInfoDf = titanicDf.isnull().sum().reset_index()
print(nullInfoDf)
printLine()
titanicDfinfo = titanicDf.info()
printLine()

#Age has Null Value 
titanicDf['Age']=SimpleImputer(strategy='mean').fit_transform(titanicDf[['Age']])
nullInfoDf = titanicDf.isnull().sum().reset_index()
print(nullInfoDf)
printLine()

#-------- Distribution Plot for Age & Fare Columns -------------------------------------- 
ageSkew = titanicDf['Age'].skew().round(decimals=2)
plt.subplot(1,2,1)
kdeplot(data = titanicDf, x = 'Age', fill=True)
plt.title('Age kdeplot With skew = {0}'.format(ageSkew))
plt.subplot(1,2,2)
#probplot --> Calculate quantiles for a probability plot, and optionally show the plot
probplot(x = titanicDf['Age'], dist='norm', fit=True,plot=plt)
plt.title('Age QQplot With skew = {0}'.format(ageSkew))
plt.show()

fareSkew = titanicDf['Fare'].skew().round(decimals=2)
plt.subplot(1,2,1)
kdeplot(data = titanicDf, x = 'Fare', fill=True)
plt.title('Fare kdeplot With skew = {0}'.format(fareSkew))
plt.subplot(1,2,2)
probplot(x = titanicDf['Age'], dist='norm', fit=True,plot=plt)
plt.title('Fare QQplot With skew = {0}'.format(fareSkew))
plt.show()

#------------ Apply FunctionTransformer on 'Age' & 'Fare' columns ------------------------------
funcTrasobj = FunctionTransformer(func=log1p)   #To create FunctionTransformer() class object & pass func=log1p
titanicDf['AgeLog'] =  funcTrasobj.fit_transform(titanicDf['Age']) #For Age - fit & transform data into log1p
titanicDf['FareLog'] = funcTrasobj.fit_transform(titanicDf['Fare'])#For Fare- fit & transform data into log1p 
titanicDf.to_csv('train_FunctionTransformer.csv',index=False)

#-------- Distribution Plot for Age & Fare Columns after FunctionTransformer() -------------------------------------- 
plt.subplot(2,2,1)
kdeplot(data = titanicDf, x = 'Age', fill=True)
plt.title('Age kdeplot With skew = {0}'.format(ageSkew))
plt.subplot(2,2,2)
probplot(x = titanicDf['Age'], dist='norm', fit=True,plot=plt)
plt.title('Age QQplot With skew = {0}'.format(ageSkew))

ageLogSkew = titanicDf['AgeLog'].skew().round(decimals=2)
plt.subplot(2,2,3)
kdeplot(data = titanicDf, x = 'AgeLog', fill=True)
plt.title('AgeLog kdeplot With skew = {0}'.format(ageLogSkew))
plt.subplot(2,2,4)
probplot(x = titanicDf['AgeLog'], dist='norm', fit=True, plot=plt)
plt.title('Agelog QQplot With skew = {0}'.format(ageLogSkew))
plt.show()

FareSkew = titanicDf['Fare'].skew().round(decimals=2)
plt.subplot(2,2,1)
kdeplot(data = titanicDf, x = 'Fare', fill=True)
plt.title('Fare kdeplot With skew = {0}'.format(FareSkew))
plt.subplot(2,2,2)
probplot(x = titanicDf['Fare'], dist='norm', fit=True,plot=plt)
plt.title('Fare QQplot With skew = {0}'.format(FareSkew))

FareLogSkew = titanicDf['FareLog'].skew().round(decimals=2)
plt.subplot(2,2,3)
kdeplot(data = titanicDf, x = 'FareLog', fill=True)
plt.title('FareLog kdeplot With skew = {0}'.format(FareLogSkew))
plt.subplot(2,2,4)
probplot(x = titanicDf['FareLog'], dist='norm', fit=True, plot=plt)
plt.title('FareLog QQplot With skew = {0}'.format(FareLogSkew))
plt.show()

#---------------------------------- Feature selection & check score ------------------------------------------
X = titanicDf.drop(columns=['Survived'])
Y = titanicDf['Survived']

#Model performance on Orignal 'Age','Fare' data 
print('Model Performance on Orignal Age,Fare -->')
trainTestModel(X = X[['Age','Fare']], Y=Y)

#Model performance on FunctionTransformer Data 'AgeLog','FareLog' data 
print('Model Performance on FunctionTransformer AgeLog ,FareLog -->')
trainTestModel(X=X[['AgeLog','FareLog']], Y=Y)

#Model performance on Data 'Age','FareLog' data 
print('Model Performance on Age ,FareLog -->')
trainTestModel(X=X[['Age','FareLog']], Y=Y)

#Model performance on Data 'AgeLog','Fare' data 
print('Model Performance on AgeLog ,Fare -->')
trainTestModel(X=X[['AgeLog','Fare']], Y=Y)