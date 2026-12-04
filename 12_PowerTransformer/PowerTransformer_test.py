from pandas import read_csv, concat, ExcelWriter
from pandas import DataFrame
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import PowerTransformer
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
import matplotlib.pyplot as plt
from seaborn import kdeplot
from scipy.stats import probplot

def printLine():
    print('-----------------------------------------------------------------------------------------------------------------------')

def plotDistribution(data, orgCol, powtraCol):
    orgColSkew = data[orgCol].skew().round(decimals=2)
    powtraColSkew = data[powtraCol].skew().round(decimals=2)
    plt.subplot(2,2,1)
    plt.title('kdeplot for orginal column {0} with skew val = {1}'.format(orgCol, orgColSkew))
    kdeplot(data=data, x=orgCol,fill=True)
    plt.subplot(2,2,2)
    probplot(x=data[orgCol], dist='norm', plot=plt)
    plt.title('QQ plot for orginal column {0} with skew val = {1}'.format(orgCol, orgColSkew))
        
    plt.subplot(2,2,3)
    plt.title('kdeplot for Power Trans column {0} with skew val = {1}'.format(powtraCol, powtraColSkew))
    kdeplot(data=data, x=powtraCol, fill=True)
    plt.subplot(2,2,4)
    probplot(x=data[powtraCol], dist='norm', plot=plt)    
    plt.title('QQ plot for power Trans column {0} with skew val = {1}'.format(powtraCol, powtraColSkew))    
    plt.show()
    
def modelPerformance(data):
    #----------- Code for orignal data ------------------------------------
    X = data[['Age','Fare']]
    Y = data['Survived']    
    listLogRegScore = cross_val_score(estimator=LogisticRegression(), X = X, y = Y, scoring='accuracy')
    print('On Orignal Data LogisticRegression Model Score = {0}'.format(sum(listLogRegScore)/len(listLogRegScore) * 100))
    listDecTreeClfScore = cross_val_score(estimator=DecisionTreeClassifier(), X = X, y = Y, scoring='accuracy')
    print('On Orignal Data DecisionTreeClassifier Model Score = {0}'.format(sum(listDecTreeClfScore)/len(listDecTreeClfScore) * 100))
    
    #----------- Code for PowerTransformer data ------------------------------------
    X = data[['AgePtVal','FarePtVal']]
    Y = data['Survived']
    listLogRegScore = cross_val_score(estimator=LogisticRegression(), X = X, y = Y, scoring='accuracy')
    print('On Power Transform Data LogisticRegression Model Score = {0}'.format(sum(listLogRegScore)/len(listLogRegScore) * 100))
    listDecTreeClfScore = cross_val_score(estimator=DecisionTreeClassifier(), X = X, y = Y, scoring='accuracy')
    print('On Power Transform Data DecisionTreeClassifier Model Score = {0}'.format(sum(listDecTreeClfScore)/len(listDecTreeClfScore) * 100))    
    printLine()
    
titanicDf = read_csv('train.csv', usecols=['Age','Fare','Survived'])
print(titanicDf.sample(10))
printLine()
nullInfoDf = titanicDf.isnull().sum().reset_index()
print(nullInfoDf)
printLine()

#To replace Null value 'Age' with mean value
titanicDf['Age'] = SimpleImputer(strategy='mean').fit_transform(titanicDf[['Age']])
nullInfoDf = titanicDf.isnull().sum().reset_index()
print(nullInfoDf)
printLine()

#Apply a power transform feature wise to make data more Normal distribution.
ptObj = PowerTransformer(method='yeo-johnson') #Method used here is 'yeo-johnson'
ptDataArray = ptObj.fit_transform(titanicDf[['Age','Fare']])
ptDf = DataFrame(data = ptDataArray, columns=['AgePtVal','FarePtVal']) #Convert numpy aaray to DataFrame
titanicDf = concat(objs=[titanicDf, ptDf], axis=1) #concat it in titanicDf

#The parameters lambdas_ -> It will provide optimal value for input features
lambdaVal = ptObj.lambdas_
kevValPair = {'key':(ptObj.feature_names_in_).tolist(),'value':lambdaVal.tolist()}
lambdaDf = DataFrame(kevValPair)

with ExcelWriter('train_yeo-johnson.xlsx', engine='openpyxl') as writer:
    titanicDf.to_excel(writer, index=False, sheet_name='train_Data') #Save titanicDf to excel file
    lambdaDf.to_excel(writer, index=False, sheet_name='lambda_Data') #Save lambda value for 'Age' & 'Fare' columns
    
#To plot Data Distribution for column 'Age' & 'AgePtVal'
plotDistribution(titanicDf, 'Age', 'AgePtVal')

#To plot Data Distribution for column 'Fare' & 'FarePtVal'
plotDistribution(titanicDf, 'Fare', 'FarePtVal')

#To get Model score on titanicDf
modelPerformance(titanicDf)