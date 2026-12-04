import pandas as pd 

titanicDf = pd.read_csv("train.csv")

#1)How big is the data 
rowCol = titanicDf.shape
print("Number of Rows = {0} and Number of Columns = {1}".format(rowCol[0], rowCol[1]))
print("---------------------------------------------------")
#2)How does the data look like
dataSample = titanicDf.sample(10) #To select 10 random sample from data frame
print(dataSample)
print("--------------------------------------------------------------------------------------------------------------")
#3)How to check data types of columns 
dataInfo = titanicDf.info()
print(dataInfo)
print("----------------------------------------------------------------------------------")
#4)Are there any missing values
print("Missing Value Information ======> ")
nullData = titanicDf.isnull().sum()
print(nullData)
print("----------------------------------------------------------------------------------")
#5)How does data look like mathematically
stat = titanicDf.describe()
print(stat)
print("----------------------------------------------------------------------------------")
#6)Are there any duplicate values
dupCheck = titanicDf.duplicated().sum()
print("Duplicate values count = {0}".format(dupCheck))
print("-----------------------------------------------------------------------------------")
#7)How is the correlation between cols ?
numericTitanicDf = titanicDf.select_dtypes(include=['number'])
corelation = numericTitanicDf.corr()
print(corelation)
print("-----------------------------------------------------------------------------------")
print("Correlation Of Survived With Other Columns =====>")
correlationSur = numericTitanicDf.corr()['Survived']
print(correlationSur)
print("-----------------------------------------------------------------------------------")