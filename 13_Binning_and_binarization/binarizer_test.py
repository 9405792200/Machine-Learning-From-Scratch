from pandas import read_csv
from sklearn.preprocessing import Binarizer


def printLine():
    print('---------------------------------------------------------------------------------------------------')

titanicDf = read_csv('train.csv', usecols=['Age','Fare','SibSp','Parch','Survived'])
print(titanicDf.sample(10))
printLine()

nullInfo = titanicDf.isnull().sum().reset_index()
print(nullInfo)
printLine()

titanicDf.dropna(inplace=True, ignore_index=True)
nullInfo = titanicDf.isnull().sum().reset_index()
print(nullInfo)
printLine()

titanicDf['family'] = titanicDf['SibSp'] + titanicDf['Parch']
print(titanicDf.sample(10))
printLine()

#Binarizer() -> Transform feature data values to 0 or 1 according to a threshold.
binObj = Binarizer(threshold = 1, copy = True) #threshold->Feature values below or equal to this are replaced by 0, above it by 1.
titanicDf['family_member'] = binObj.fit_transform(titanicDf[['family']])

print(titanicDf.sample(10))
printLine()
titanicDf.to_csv('titanic_Binarizer.csv', index=False)
