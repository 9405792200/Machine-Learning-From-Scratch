from pandas import read_csv
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from numpy import cumsum
import matplotlib.pyplot as plt

def printLine():
    print('----------------------------------------------------------------------------------------------------------------------------------')

digitDf = read_csv('digit.csv')
print('Shape = {0}'.format(digitDf.shape))
printLine()
print('Sample DataFrame :->')
print(digitDf.sample(10))
printLine()

print('Null Information :-> ')
nullInfoDf = digitDf.isnull().sum().reset_index()
nullInfoDf.columns = ['Col Name','Count']
print(nullInfoDf)
printLine()

X = digitDf[digitDf.columns.drop('target')]
Y = digitDf['target']

stdObj = StandardScaler()
X = stdObj.fit_transform(X)

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

logregObj = LogisticRegression(max_iter=2000)
logregObj.fit(X_train, Y_train)
testScore = logregObj.score(X_test, Y_test)
print('Test Data Model Score = {0}'.format(testScore*100))
printLine()

#Principal component analysis (PCA). It is used to reduce number of feature/Dimension 
pcaObj = PCA(n_components=49) #n_componentsint, Number of components to keep, here it will reduce number of feature from 64 to 49
#To get n_components value, run your code in for loop from 1 to no.of feature & check max good score for index, that index will be n_components value
pcaNewFeature = pcaObj.fit_transform(X)
X_train, X_test, Y_train, Y_test = train_test_split(pcaNewFeature, Y, test_size=0.2, random_state=42) 
logregObj = LogisticRegression(max_iter=2000)
logregObj.fit(X_train, Y_train)
testScore = logregObj.score(X_test, Y_test)
print('Test Data Model Score After PCA = {0}'.format(testScore*100))
printLine()

coVarianceMatrix = pcaObj.get_covariance() #To get covariance matrix for each feature
print('covariance matrix is :->')
print(coVarianceMatrix)
print('Shape of covariance matrix = {0}'.format(coVarianceMatrix.shape))
printLine()
print('EigenVector is :-> ')
print(pcaObj.components_) #To get eigenvector  
print('Shape of eigenvector = {0}'.format(pcaObj.components_.shape))
printLine()
print('EigenValue is :-> ') #To get eigenvalue, for principle component feature  
print(pcaObj.explained_variance_)
print('Shape of eigenvalue = {0}'.format(pcaObj.explained_variance_.shape))
printLine()
print('Varience % Ration is :->')
print(pcaObj.explained_variance_ratio_)
print('Shape of Varience Ratio = {0}'.format(pcaObj.explained_variance_ratio_.shape))
printLine()

cumsumExpVarRation = cumsum(a=pcaObj.explained_variance_ratio_) #To get cumulative sum for explained_variance_ratio_
plt.plot(cumsumExpVarRation) #Choose the number of components where the curve starts to level off or reaches a target threshold (e.g., 90% of total variance)
plt.show()