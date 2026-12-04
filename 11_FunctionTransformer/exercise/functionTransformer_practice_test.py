from pandas import read_csv
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import FunctionTransformer
from numpy import log1p, square, sqrt, reciprocal
from seaborn import kdeplot
import matplotlib.pyplot as plt
from scipy.stats import probplot
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import cross_val_score

def printLine():
    print('-----------------------------------------------------------------------------------------------------')

def checkDistributionModelScore(data, colNameAgeOrg, colNameAgeFt, colNmaeFareOrg, colNameFareFt):
    #------------------ code for Age columns --------------------------------------
    ageOrgSkew = data[colNameAgeOrg].skew().round(decimals=2)
    ageFtSkew  = data[colNameAgeFt].skew().round(decimals=2)
    plt.subplot(2,2,1)
    kdeplot(data=data, x=colNameAgeOrg, fill=True)
    plt.title('kdeplot for orignal {0} with skew = {1}'.format(colNameAgeOrg, ageOrgSkew))
    plt.subplot(2,2,2)
    probplot(x=data[colNameAgeOrg], dist='norm', plot=plt)
    plt.title('QQplot for orignal {0} with skew = {1}'.format(colNameAgeOrg, ageOrgSkew))    
    plt.subplot(2,2,3)
    kdeplot(data=data, x=colNameAgeFt, fill=True)
    plt.title('kdeplot for tranform {0} with skew = {1}'.format(colNameAgeFt, ageFtSkew))
    plt.subplot(2,2,4)
    probplot(x=data[colNameAgeFt], dist='norm', plot=plt)
    plt.title('QQplot for tranform {0} with skew = {1}'.format(colNameAgeFt, ageFtSkew))    
    plt.show()
    
    #------------------ code for Fare columns --------------------------------------
    fareOrgSkew = data[colNmaeFareOrg].skew().round(decimals=2)
    fareFtSkew  = data[colNameFareFt].skew().round(decimals=2)
    plt.subplot(2,2,1)
    kdeplot(data=data, x=colNmaeFareOrg, fill=True)
    plt.title('kdeplot for orginal {0} with skew = {1}'.format(colNmaeFareOrg, fareOrgSkew))
    plt.subplot(2,2,2)
    probplot(x=data[colNmaeFareOrg], dist='norm', plot=plt)
    plt.title('QQplot for orginal {0} with skew = {1}'.format(colNmaeFareOrg, fareOrgSkew))    
    plt.subplot(2,2,3)
    kdeplot(data=data, x=colNameFareFt, fill=True)
    plt.title('kdeplot for transform {0} with skew = {1}'.format(colNameFareFt, fareFtSkew))
    plt.subplot(2,2,4)
    probplot(x=data[colNameFareFt], dist='norm', plot=plt)
    plt.title('QQplot for tranform {0} with skew = {1}'.format(colNameFareFt, fareFtSkew))    
    plt.show()
    
    #------------------------- Code for Model Performance -----------------------------------------------------
    X = data[[colNameAgeOrg, colNmaeFareOrg]]
    Y = data['Survived']
    logRegScore = cross_val_score(estimator=LogisticRegression(), X=X, y=Y, cv=10, scoring='accuracy')
    print('LogisticRegression() Score For Orignal Data = {0}'.format(sum(logRegScore)/len(logRegScore) * 100))    
    decTreeClsScore = cross_val_score(estimator=DecisionTreeClassifier(), X=X, y=Y, cv=10, scoring='accuracy')       
    print('DecisionTreeClassifier() Score For Orignal Data = {0}'.format(sum(decTreeClsScore)/len(decTreeClsScore) * 100))    
    
    X = data[[colNameAgeFt, colNameFareFt]]
    Y = data['Survived']
    logRegScore = cross_val_score(estimator=LogisticRegression(), X=X, y=Y, cv=10, scoring='accuracy')
    print('LogisticRegression() Score For Trasnform Data = {0}'.format(sum(logRegScore)/len(logRegScore) * 100))    
    decTreeClsScore = cross_val_score(estimator=DecisionTreeClassifier(), X=X, y=Y, cv=10, scoring='accuracy')       
    print('DecisionTreeClassifier() Score For Trasnform Data = {0}'.format(sum(decTreeClsScore)/len(decTreeClsScore) * 100))    
    

titanicDf = read_csv('train.csv', usecols=['Age','Fare','Survived'])
print(titanicDf.sample(10))
printLine()

nullDf = titanicDf.isnull().sum().reset_index()
print(nullDf)
printLine()

#'Age' has missing values here use SimpleImputer() to calculate mean & replace with Null mean value
titanicDf['Age'] = SimpleImputer(strategy='mean').fit_transform(titanicDf[['Age']])
nullDf = titanicDf.isnull().sum().reset_index()
print(nullDf)
printLine()

ftObj = FunctionTransformer(func=log1p) #Here log1p FunctionTransformer on 'Age' & 'Fare' columns  
trDf = ftObj.fit_transform(titanicDf[['Age','Fare']])
titanicDf['AgeLog']  = trDf['Age']
titanicDf['FareLog'] = trDf['Fare'] 

ftObj = FunctionTransformer(func=square) #Here square FunctionTransformer on 'Age' & 'Fare' columns  
trDf = ftObj.fit_transform(titanicDf[['Age','Fare']])
titanicDf['AgeSquare']  = trDf['Age']
titanicDf['FareSquare'] = trDf['Fare']

ftObj = FunctionTransformer(func=sqrt) #Here sqrt FunctionTransformer on 'Age' & 'Fare' columns  
trDf = ftObj.fit_transform(titanicDf[['Age','Fare']])
titanicDf['AgeSqrt']  = trDf['Age']
titanicDf['FareSqrt'] = trDf['Fare']

ftObj = FunctionTransformer(func=reciprocal) #Here reciprocal FunctionTransformer on 'Age' & 'Fare' columns  
titanicDf['Fare'] = titanicDf['Fare'] + 0.0001 # To use reciprocal data should not be Zero
trDf = ftObj.fit_transform(titanicDf[['Age','Fare']])
titanicDf['AgeReciprocal']  = trDf['Age']
titanicDf['FareReciprocal'] = trDf['Fare']

print(titanicDf.sample(10))
printLine()

titanicDf.to_csv('train_FuncTransData.csv',index=False) #Just to save FunctionTransformer() data to csv file

print('Data & Model Score After log1p Distribution :--> ')
checkDistributionModelScore(data=titanicDf, colNameAgeOrg='Age', colNameAgeFt='AgeLog', colNmaeFareOrg='Fare', colNameFareFt='FareLog')
printLine()

print('Data & Model Score After squre Distribution :--> ')
checkDistributionModelScore(data=titanicDf, colNameAgeOrg='Age', colNameAgeFt='AgeSquare', colNmaeFareOrg='Fare', colNameFareFt='FareSquare')
printLine()

print('Data & Model Score After Sqrt Distribution :--> ')
checkDistributionModelScore(data=titanicDf, colNameAgeOrg='Age', colNameAgeFt='AgeSqrt', colNmaeFareOrg='Fare', colNameFareFt='FareSqrt')
printLine()

print('Data & Model Score After Reciprocal Distribution :--> ')
checkDistributionModelScore(data=titanicDf, colNameAgeOrg='Age', colNameAgeFt='AgeReciprocal', colNmaeFareOrg='Fare', colNameFareFt='FareReciprocal')
printLine()