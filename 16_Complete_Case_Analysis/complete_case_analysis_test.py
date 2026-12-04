from pandas import read_csv
from seaborn import kdeplot,countplot
import matplotlib.pyplot as plt

def printLine():
    print('---------------------------------------------------------------------------------------------------------------')

def plotCCAData(orignalDf, ccaDf, colNames):
    numericCols = ccaDf[colNames].select_dtypes(include='number').columns.tolist()
    categoricalCols = ccaDf[colNames].select_dtypes(include='object').columns.tolist()
    
    for colName in numericCols:
        kdeplot(data=orignalDf, x = colName, fill=True, label='Orignal Data')
        kdeplot(data=ccaDf, x = colName, fill=True, label='CCA Data')
        plt.legend()
        plt.show()
    
    for colName in categoricalCols:
        countplot(data=orignalDf, x = colName, label='Orignal Data')
        countplot(data=ccaDf, x = colName, label='CCA Data')
        plt.legend()
        plt.show()

jobDf = read_csv('data_science_job.csv')
print(jobDf.sample(10))
printLine()

rowColCount = jobDf.shape
print('Orignal Data Size = {0}'.format(rowColCount))
printLine()

jobDf.info()
printLine()

print('Null Data count :-> ')
nullDataInfo = jobDf.isnull().sum().reset_index()
print(nullDataInfo)
printLine()

print('Null Data Percentage :-> ')
nullDataInfo = (jobDf.isnull().mean()*100).reset_index()
nullDataInfo.columns = ['colNames','nullPercentage']
print(nullDataInfo)
printLine()

print('Column To Perform CCA :-> ')
#check columns name which has less than 5% null values  
colNameForCCA = nullDataInfo[(nullDataInfo['nullPercentage'] < 5) & (nullDataInfo['nullPercentage'] > 0)]['colNames'].tolist() 
print(colNameForCCA)
printLine()

print(jobDf[colNameForCCA].sample(10))
printLine()

#Remove Row which has Null value columns 
newJobDf = jobDf.dropna(subset=colNameForCCA)
rowColCountDrop = newJobDf.shape
print('Afetr Drop Data Size = {0}'.format(rowColCountDrop))
printLine()

print('After Drop Percentage Data We Have = {0}'.format(rowColCountDrop[0]/rowColCount[0] * 100))
printLine()

plotCCAData(jobDf, newJobDf, colNameForCCA)