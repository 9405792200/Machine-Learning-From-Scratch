from pandas import read_csv
from numpy import where 
from seaborn import kdeplot, boxplot
import matplotlib.pyplot as plt
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LogisticRegression

def printLine():
    print('-----------------------------------------------------------------------------------')

def plotGraph(data, colNames):
    lenCount = len(colNames)
    index = 0 
    for colName in colNames:
        index = index + 1
        plt.subplot(1, lenCount, index)
        skew = data[colName].skew()
        kdeplot(data=data, x=colName, fill=True)
        plt.title('{0} = {1}'.format(colName, skew))    
    plt.show()   
    
    index = 0
    for colName in colNames:
        index = index + 1
        plt.subplot(1, lenCount, index)        
        boxplot(data=data, y=colName)
        plt.title(colName)    
    plt.show() 


def outlierCalculation(data, colNames):
    lowerUpperLimitList = list()
    for colName in colNames:
        lowerLimit = data[colName].quantile(0.01) #Here we can mention 0.01 or 0.05
        upperLimit = data[colName].quantile(0.99) #Here we can mention 0.99 or 0.95
        data[colName+'_outlier'] = where( 
                                            (data[colName] < lowerLimit) | (data[colName] > upperLimit), 
                                            'Yes',
                                            'No'
                                        )
        lowerUpperLimitList.append(lowerLimit)
        lowerUpperLimitList.append(upperLimit)
    return data, lowerUpperLimitList

def modelScore(data):
    X = data[['cgpa','placement_exam_marks']]
    Y = data['placed']
    
    scoreList = cross_val_score(estimator=LogisticRegression(), X=X, y=Y, cv=15)
    print('LogisticRegression() Model Score = {0}'.format(sum(scoreList)/len(scoreList)*100))
    
placementDf = read_csv('placement.csv')
print('shape of Df = {0}'.format(placementDf.shape))
printLine()
print(placementDf.sample(10))
printLine()

print('Null Informantion :->')
nullInfo = placementDf.isnull().sum().reset_index()
nullInfo.columns = ['col Names','count']
print(nullInfo)
printLine()

placementDf, lowerUpperLimit = outlierCalculation(placementDf, ['cgpa','placement_exam_marks'])
print('Lower Upper Limit = {0}'.format(lowerUpperLimit))
printLine()
plotGraph(data=placementDf, colNames=['cgpa','placement_exam_marks'])
print('Model Score On Orignal Data :->')
modelScore(data=placementDf)
printLine()

#Capping outlier It with min & max value
placementDf['cgpa'] = where(placementDf['cgpa'] < lowerUpperLimit[0], lowerUpperLimit[0], placementDf['cgpa'])
placementDf['cgpa'] = where(placementDf['cgpa'] > lowerUpperLimit[1], lowerUpperLimit[1], placementDf['cgpa'])

placementDf['placement_exam_marks'] = where(placementDf['placement_exam_marks'] < lowerUpperLimit[2], lowerUpperLimit[2], placementDf['placement_exam_marks'])
placementDf['placement_exam_marks'] = where(placementDf['placement_exam_marks'] > lowerUpperLimit[3], lowerUpperLimit[3], placementDf['placement_exam_marks'])

plotGraph(data=placementDf, colNames=['cgpa','placement_exam_marks'])
print('Model Score On Capping Data :->')
modelScore(data=placementDf)
printLine()

#Remove Outlier data after detection
placementCleanDf = placementDf[(placementDf['cgpa_outlier'] == 'No') & (placementDf['placement_exam_marks_outlier'] == 'No')]
print('Shape of DataFrame = {0}'.format(placementCleanDf.shape))
printLine()
plotGraph(data=placementCleanDf, colNames=['cgpa','placement_exam_marks'])
print('Model Score On After Removing Outlier Data :->')
modelScore(data=placementCleanDf)
printLine()

print(placementDf.sample(10))
printLine()

placementDf.to_csv('placement_outlier.csv',index=False)
printLine()