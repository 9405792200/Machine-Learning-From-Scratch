from pandas import read_csv, DataFrame, concat, ExcelWriter
from seaborn import kdeplot
from scipy.stats import probplot
import matplotlib.pyplot as plt
from sklearn.preprocessing import PowerTransformer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score

def printLine():
    print('--------------------------------------------------------------------------------------------------------------------')

def plotDistribution(data, colNames):          
    for colName in colNames:
        skewVal = data[colName].skew().round(decimals=2)
        plt.subplot(2,2,1)
        kdeplot(data=data, x=colName, fill=True)
        plt.title('kdeplot {0} skew = {1}'.format(colName, skewVal))
        plt.subplot(2,2,2)
        probplot(x=data[colName], dist='norm', plot=plt)
        plt.title('QQPlot {0} skew = {1}'.format(colName, skewVal))
        
        colName = colName + ' yeo-johnson'        
        ptSkewVal = data[colName].skew().round(decimals=2)
        plt.subplot(2,2,3)
        kdeplot(data=data, x=colName, fill=True)
        plt.title('kdeplot {0} skew = {1}'.format(colName, ptSkewVal))
        plt.subplot(2,2,4)
        probplot(x=data[colName], dist='norm', plot=plt)
        plt.title('QQPlot {0} skew = {1}'.format(colName, ptSkewVal))        
        plt.show()

def modelPerformance(data, featureNameIn, featureNameOut):
    X = data[featureNameIn]
    Y = data[featureNameOut]    
    crossValScoreLinRegList = cross_val_score(estimator=LinearRegression(), X = X, y = Y, cv=10)
    print('Score for LinearRegression() on orignal Data = {0}'.format(sum(crossValScoreLinRegList)/len(crossValScoreLinRegList) * 100))
    
    featureNameIn = [name + ' yeo-johnson' for name in featureNameIn] #just change feature names by aading string 'yeo-johnson'
    X = data[featureNameIn]
    Y = data[featureNameOut]    
    crossValScoreLinRegList = cross_val_score(estimator=LinearRegression(), X = X, y = Y, cv=10)
    print('Score for LinearRegression() on yeo-johnson PowerTransformer Data = {0}'.format(sum(crossValScoreLinRegList)/len(crossValScoreLinRegList) * 100))
    
concreateDf = read_csv('concrete_data.csv')
print(concreateDf.sample(10))
printLine()
rowColtup=concreateDf.shape
print('DataFrame Size = {0}'.format(rowColtup))
printLine()

#To check missing values
nullInfoDf = concreateDf.isnull().sum().reset_index()
print(nullInfoDf)
printLine()

X = concreateDf.drop(columns=['Strength'])
Y = concreateDf['Strength']

#Here we will use PowerTransformer for Normal Distribution
ptObj = PowerTransformer(method='yeo-johnson') #Create obj
transDataArray = ptObj.fit_transform(X) #fit_transform() feature

featureName = ptObj.get_feature_names_out().tolist()

featureNameOut = [name + ' yeo-johnson' for name in featureName] #just change feature names by aading string 'yeo-johnson'
ptYeoJohnsonDf = DataFrame(data=transDataArray, columns=featureNameOut) 
concreateDf = concat(objs=[concreateDf, ptYeoJohnsonDf], axis=1) #concat DataFrame

featureLambdaVal = {'Feature Name' : featureName, 'Lambda Value': ptObj.lambdas_}
featureLambdaDf = DataFrame(featureLambdaVal)

#To plot distribution of Data
plotDistribution(concreateDf, X.columns.tolist())

#To check Model Performance on Orignal Data  and Transform Data
modelPerformance(concreateDf, X.columns.tolist(), 'Strength')
printLine()

#To save data to file 
with ExcelWriter('concrete_data_yeo-johnson.xlsx', engine='openpyxl') as writer:
    concreateDf.to_excel(writer, index=False, sheet_name='concrete yeo-johnson Data')
    featureLambdaDf.to_excel(writer, index=False, sheet_name='concrete Lambdas Data')
