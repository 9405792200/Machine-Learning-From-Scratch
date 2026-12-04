from pandas import read_csv, DataFrame
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA

def printLine():
    print('-------------------------------------------------------------------------------------------')

trainDf = read_csv('train.csv')
trainDf.drop(columns=['Name','Ticket','PassengerId','Cabin'], inplace=True)
print('Shape = {0}'.format(trainDf.shape))
printLine()
print('Sample Data :-> ')
print(trainDf.sample(10))
printLine()

nullDf = trainDf.isnull().sum().reset_index()
nullDf.columns = ['Col Name','Count']
print('Null DataFrame Data :-> ')
print(nullDf)
printLine()

simImpObj = SimpleImputer(strategy='mean') #For Column 'Age'
trainDf[['Age']] = simImpObj.fit_transform(trainDf[['Age']]) 
simImpObj = SimpleImputer(strategy='most_frequent') #For column 'Embarked'
trainDf[['Embarked']] = simImpObj.fit_transform(trainDf[['Embarked']])

nullDf = trainDf.isnull().sum().reset_index()
nullDf.columns = ['Col Name','Count']
print('Null DataFrame Data After SimpleImputer:-> ')
print(nullDf)
printLine()

colTrObj = ColumnTransformer([('ohe',OneHotEncoder(sparse_output=False), ['Sex','Embarked'])],
remainder='passthrough',
verbose_feature_names_out=False)
colTrData = colTrObj.fit_transform(trainDf)

trainDf = DataFrame(data=colTrData, columns=colTrObj.get_feature_names_out()) #To conver array into DataFrame
XColNames = trainDf.columns.tolist()
XColNames.remove('Survived')
YColName = 'Survived'

X = trainDf[XColNames]
Y = trainDf[YColName]
print(trainDf.sample(10))
printLine()

X_train, X_test, Y_train, Y_test = train_test_split(X,Y, test_size=0.2, random_state=42)
modelObj = LogisticRegression(max_iter=2000)
modelObj.fit(X_train, Y_train)
testScore = modelObj.score(X_test, Y_test)
print('Before PCA model Score = {0}'.format(testScore*100))
printLine()

indexScoreDict = dict()
for com in range(1, len(XColNames)+1):
    pcaObj = PCA(n_components=com) #pass n_components in for loop to get model score in each loop
    pcaNewFeature = pcaObj.fit_transform(trainDf[XColNames])
    X_train, X_test, Y_train, Y_test = train_test_split(pcaNewFeature, Y, test_size=0.2, random_state=42)
    modelObj = LogisticRegression(max_iter=2000)
    modelObj.fit(X_train, Y_train)
    testScore = modelObj.score(X_test, Y_test)
    indexScoreDict[com] = testScore * 100

print('PCA n component & score:->')
print(indexScoreDict)
printLine()
print('Covariance Matrix is ==>')
matrix = pcaObj.get_covariance() #To get covarince matrix
print(matrix)
print('Shape of covarince Matrix = {0}'.format(matrix.shape))
printLine()

print('Eigenvector is ==>')
eigenVector = pcaObj.components_ #To get eigenVector
print(eigenVector)
print('Shape of Eigenvector = {0}'.format(eigenVector.shape))
printLine()

print('Eigenvalue is ===>')
eigenvalue = pcaObj.explained_variance_ #To get eigenvalue 
print(eigenvalue.tolist())
print('Shape of Eigenvalue = {0}'.format(eigenvalue.shape))
printLine()

print('Eigenvalue ratio is ===>')
eigenValueRatio = pcaObj.explained_variance_ratio_ #To get eigenvalue % ratio 
print(eigenValueRatio.tolist())
print('Shape of Eigenvalue Ratio = {0}'.format(eigenValueRatio.shape))
printLine()

maxKey = max(indexScoreDict, key=indexScoreDict.get)
print('Good Value For PCA n_components Is = {0} With Score = {1}'.format(maxKey,indexScoreDict[maxKey]))
printLine()

pcaObj = PCA(n_components=maxKey)
pcaNewFeature = pcaObj.fit_transform(trainDf[XColNames])
X_train, X_test, Y_train, Y_test = train_test_split(pcaNewFeature, Y, test_size=0.2, random_state=42)
modelObj = LogisticRegression(max_iter=2000)
modelObj.fit(X_train, Y_train)
testScore = modelObj.score(X_test, Y_test)
print('After PCA model Score = {0} for n_components = {1}'.format(testScore*100, maxKey))
printLine()