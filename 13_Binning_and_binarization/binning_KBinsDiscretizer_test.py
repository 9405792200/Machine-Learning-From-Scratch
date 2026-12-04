from pandas import read_csv
from sklearn.preprocessing import KBinsDiscretizer


def printLine():
    print('------------------------------------------------------------------------------------------------------------------------')

titanicDf = read_csv('train.csv', usecols=['Age','Fare','Survived'])
print(titanicDf.sample(5))
printLine()

titanicDfInfo = titanicDf.info()
print(titanicDfInfo)
printLine()

nullDf = titanicDf.isnull().sum().reset_index()
print(nullDf)
printLine()

titanicDf.dropna(inplace=True, ignore_index=True) #Remove null values rows from DataFrame

nullDf = titanicDf.isnull().sum().reset_index()
print(nullDf)
printLine()

#KBinsDiscretizer() -> Bin continuous data into intervals.
kbinsDisObj = KBinsDiscretizer(n_bins = 10, encode = 'ordinal', strategy = 'uniform') # strategy=‘uniform’: All bins in each feature have identical widths.
titanicDf['Age_uniform'] = kbinsDisObj.fit_transform(titanicDf[['Age']])
print('Age bin_edges_ : {0}'.format(kbinsDisObj.bin_edges_)) #The edges of each bin
printLine()
titanicDf['Fare_uniform'] = kbinsDisObj.fit_transform(titanicDf[['Fare']])
print('Fare bin_edges_ : {0}'.format(kbinsDisObj.bin_edges_)) #The edges of each bin
printLine()

kbinsDisObj = KBinsDiscretizer(n_bins = 10, encode = 'ordinal', strategy = 'quantile') # strategy=‘quantile’: All bins in each feature have the same number of points.
titanicDf['Age_quantile'] = kbinsDisObj.fit_transform(titanicDf[['Age']])
print('Age bin_edges_ : {0}'.format(kbinsDisObj.bin_edges_)) #The edges of each bin
printLine()
titanicDf['Fare_quantile'] = kbinsDisObj.fit_transform(titanicDf[['Fare']])
print('Fare bin_edges_ : {0}'.format(kbinsDisObj.bin_edges_)) #The edges of each bin
printLine()

kbinsDisObj = KBinsDiscretizer(n_bins = 10, encode = 'ordinal', strategy = 'kmeans') # strategy=‘kmeans’: Values in each bin have the same nearest center of a 1D k-means cluster.
titanicDf['Age_kmeans'] = kbinsDisObj.fit_transform(titanicDf[['Age']])
print('Age bin_edges_ : {0}'.format(kbinsDisObj.bin_edges_)) #The edges of each bin
printLine()
titanicDf['Fare_kmeans'] = kbinsDisObj.fit_transform(titanicDf[['Fare']])
print('Fare bin_edges_ : {0}'.format(kbinsDisObj.bin_edges_)) #The edges of each bin
printLine()

titanicDf.to_csv('titanic_bin.csv',index=False)