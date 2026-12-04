from pandas import read_csv
from sklearn.impute import KNNImputer

def printLine():
    print('-----------------------------------------')

testDf = read_csv('test.csv')

testDf.info()
printLine()

print(testDf)
printLine()

nullInfo = testDf.isnull().sum().reset_index()
nullInfo.columns = ['Col Name','Count']
print(nullInfo)
printLine()

#Imputation for completing missing values using k-Nearest Neighbors
#weights = ‘uniform’  : uniform weights. All points in each neighborhood are weighted equally.
#weights = ‘distance’ : weight points by the inverse of their distance. in this case, closer neighbors of a query point will have a greater influence than neighbors which are further away.
knnImpObj = KNNImputer(n_neighbors = 3, weights = 'uniform')
testDf[knnImpObj.get_feature_names_out()] = knnImpObj.fit_transform(testDf[['feature1','feature2','feature3','feature4']])

print(testDf)
printLine()


