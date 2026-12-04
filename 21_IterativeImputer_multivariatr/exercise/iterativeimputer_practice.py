from pandas import read_csv, DataFrame, concat
from sklearn.preprocessing import OneHotEncoder
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer, SimpleImputer, KNNImputer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score
from seaborn import kdeplot, boxplot
import matplotlib.pyplot as plt

def printLine():
    print('-------------------------------------------------------------------------------------')

def plotGraph(data):
    colNames = data.columns.tolist()
    missingIndColsNames = [colName for colName in colNames if colName.startswith('missingindicator_')]
    emptyColNames = [missingColName.replace('missingindicator_','') for missingColName in missingIndColsNames]
    
    for colName in emptyColNames:        
        orignalDf = data[data['missingindicator_' + colName] == 0] 
        kdeplot(data=orignalDf, x=colName, fill=True, label='Orignal Data')
        kdeplot(data=data, x=(colName + '_mean'), fill=True, label='mean Data')   
        kdeplot(data=data, x=(colName + '_median'), fill=True, label='median Data')   
        kdeplot(data=data, x=(colName + '_knn'), fill=True, label='knn imputed Data')   
        kdeplot(data=data, x=colName, fill=True, label='IterativeImputer Data')   
        plt.title(colName)     
        plt.legend()    
        plt.show()
        
        plt.subplot(1,5,1)
        boxplot(data = orignalDf, y = colName)
        plt.title('Orignal')
        plt.subplot(1,5,2)
        boxplot(data = data, y = colName)
        plt.title('IterativeImputer')    
        plt.subplot(1,5,3)
        boxplot(data = data, y = (colName + '_mean'))
        plt.title('Mean')
        plt.subplot(1,5,4)
        boxplot(data = data, y = (colName + '_median'))
        plt.title('Median')
        plt.subplot(1,5,5)
        boxplot(data = data, y = (colName + '_knn'))
        plt.title('KNN Imputed')
        plt.show()    


def modelPerformance(data):
    cvVal = 2
    X = data[['R&D Spend_mean','Administration_mean','Marketing Spend_mean','State_California','State_Florida','State_New York']]
    Y = data['Profit']    
    scoreList = cross_val_score(estimator = LinearRegression(), X = X, y = Y, cv = cvVal, scoring='explained_variance')    
    print('LinearRegression() Model Score With Mean Imputation = {0}'.format(sum(scoreList)/len(scoreList)*100))
    
    X = data[['R&D Spend_median','Administration_median','Marketing Spend_median','State_California','State_Florida','State_New York']]
    Y = data['Profit']    
    scoreList = cross_val_score(estimator = LinearRegression(), X = X, y = Y, cv = cvVal, scoring='explained_variance')
    print('LinearRegression() Model Score With Median Imputation = {0}'.format(sum(scoreList)/len(scoreList)*100))
    
    X = data[['R&D Spend_knn','Administration_knn','Marketing Spend_knn','State_California','State_Florida','State_New York']]
    Y = data['Profit']    
    scoreList = cross_val_score(estimator = LinearRegression(), X = X, y = Y, cv = cvVal, scoring='explained_variance')
    print('LinearRegression() Model Score With KNN Imputation = {0}'.format(sum(scoreList)/len(scoreList)*100))
    
    X = data[['R&D Spend','Administration','Marketing Spend','State_California','State_Florida','State_New York']]
    Y = data['Profit']    
    scoreList = cross_val_score(estimator = LinearRegression(), X = X, y = Y, cv = cvVal, scoring='explained_variance')
    print('LinearRegression() Model Score With Iterative Imputation = {0}'.format(sum(scoreList)/len(scoreList)*100))            

print('Sample Data :-> ')
startupDf = read_csv('50_Startups.csv')
print('Shape of DF = {0}'.format(startupDf.shape))
printLine()
print(startupDf.sample(10))
printLine()

print('Null DataFrame Information :-> ')
nullDf = startupDf.isnull().sum().reset_index()
print(nullDf)
printLine()

print('Unique Value Of State = {0}'.format(startupDf['State'].unique()))
printLine()

oheObj = OneHotEncoder(sparse_output=False, drop=None) #OneHotEncoder for state columns
oheData = oheObj.fit_transform(startupDf[['State']])
oheDf = DataFrame(data = oheData, columns = oheObj.get_feature_names_out()) #Convert array to DataFrame

startupDf = concat(objs=[startupDf, oheDf], axis=1) #concat DataFrames to One DataFrame 
startupDf.drop(columns = ['State'], inplace=True) #Remove 'State' columns 

XcolName = startupDf.columns.tolist()
XcolName.remove('Profit')
print(XcolName)
printLine()

simImpObj = SimpleImputer(strategy='mean') #SimpleImputer with strategy mean 
startupDf[['R&D Spend_mean','Administration_mean','Marketing Spend_mean']] = simImpObj.fit_transform(startupDf[['R&D Spend','Administration','Marketing Spend']])

simImpObj = SimpleImputer(strategy='median') #SimpleImputer with strategy median
startupDf[['R&D Spend_median','Administration_median','Marketing Spend_median']] = simImpObj.fit_transform(startupDf[['R&D Spend','Administration','Marketing Spend']])

knnImpObj = KNNImputer(n_neighbors=5)
knnData = knnImpObj.fit_transform(startupDf[XcolName]) #here pass all feature as KNNImputer() is multivariate imputer
startupDf['R&D Spend_knn'] = knnData[:,0]
startupDf['Administration_knn'] = knnData[:,1]
startupDf['Marketing Spend_knn'] = knnData[:,2]

iterativeImpObj = IterativeImputer(max_iter=30, add_indicator=True)
startupDf[iterativeImpObj.get_feature_names_out()] = iterativeImpObj.fit_transform(startupDf[XcolName]) #here pass all feature as IterativeImputer() is multivariate imputer

print(startupDf.sample(10))
printLine()
printLine()

print('Col Names = {0}'.format(startupDf.columns.tolist()))
printLine()

plotGraph(startupDf)
modelPerformance(startupDf)
printLine()