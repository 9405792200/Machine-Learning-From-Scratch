from pandas import read_csv, DataFrame, concat
from sklearn.preprocessing import KBinsDiscretizer
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier

def printLine():
    print('----------------------------------------------------------------------------------------------------------')

def modelPerformance(data, feature_in, feature_out):
    X = data[feature_in]
    Y = data[feature_out]
    
    scoreList = cross_val_score(estimator = DecisionTreeClassifier(), X = X, y = Y, cv = 10) 
    print('DecisionTreeClassifier() Model Score = {0}'.format(sum(scoreList)/len(scoreList)* 100))    

titanicDf = read_csv('train.csv', usecols=['Age','Fare','Survived'])
print(titanicDf.sample(10))
printLine()

print(titanicDf.info())
printLine()

titanicDf.dropna(inplace=True, ignore_index=True)
print(titanicDf.info())
printLine()

binSize = 10

kbinDisObj = KBinsDiscretizer(n_bins = binSize, encode = 'ordinal', strategy = 'uniform')
binData = kbinDisObj.fit_transform(titanicDf[['Age','Fare']])
featureNames = kbinDisObj.get_feature_names_out().tolist()
featureNames = [name + '_uniform' for name in featureNames] 
binUniformDataDf = DataFrame(data = binData, columns=featureNames) #Create DataFrame from Array

kbinDisObj = KBinsDiscretizer(n_bins = binSize, encode = 'ordinal', strategy = 'quantile')
binData = kbinDisObj.fit_transform(titanicDf[['Age','Fare']])
featureNames = kbinDisObj.get_feature_names_out().tolist()
featureNames = [name + '_quantile' for name in featureNames] 
binQuantileDataDf = DataFrame(data = binData, columns=featureNames) #Create DataFrame from Array

kbinDisObj = KBinsDiscretizer(n_bins = binSize, encode = 'ordinal', strategy = 'kmeans')
binData = kbinDisObj.fit_transform(titanicDf[['Age','Fare']])
featureNames = kbinDisObj.get_feature_names_out().tolist()
featureNames = [name + '_kmeans' for name in featureNames] 
binKmeansDataDf = DataFrame(data = binData, columns=featureNames) #Create DataFrame from Array

titanicBinDf = concat(objs=[titanicDf, binUniformDataDf, binQuantileDataDf ,binKmeansDataDf, ], axis=1) #Combine All df in One
titanicBinDf.to_csv('titanic_bin.csv',index=False)

print('modelPerformance on Orignal Data :-> ')
modelPerformance(titanicBinDf, ['Age','Fare'], 'Survived')
printLine()
print('modelPerformance on Uniform Data :-> ')
modelPerformance(titanicBinDf, ['Age_uniform','Fare_uniform'], 'Survived')
printLine()
print('modelPerformance on Quantile Data :-> ')
modelPerformance(titanicBinDf, ['Age_quantile','Fare_quantile'], 'Survived')
printLine()
print('modelPerformance on Kmeans Data :-> ')
modelPerformance(titanicBinDf, ['Age_kmeans','Fare_kmeans'], 'Survived')
printLine()
