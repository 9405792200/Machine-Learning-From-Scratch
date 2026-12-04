from pandas import read_csv
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.ensemble import BaggingClassifier
from sklearn.metrics import accuracy_score

def printLine():
    print('--------------------------------------------------------------------------------------------------------')

def modelPerformance(baggClsObj, X_test, Y_test):
    modelPrediction = baggClsObj.predict(X_test)
    score = accuracy_score(y_true=Y_test, y_pred=modelPrediction)
    print('Feature Names In = {}'.format(baggClsObj.feature_names_in_.tolist()))
    print('Shape of estimator Sample = {}'.format(baggClsObj.estimators_samples_[0].shape))
    print('Shape of estimator features = {}'.format(baggClsObj.estimators_features_[0].shape))
    count = 0        
    for estimator in baggClsObj.estimators_:        
        estimatorPred = estimator.predict(X_test.iloc[:, baggClsObj.estimators_features_[count]].to_numpy())
        estimatorScore = accuracy_score(y_true=Y_test, y_pred=estimatorPred)
        count = count + 1
        #print('{} Model {} score = {}'.format(estimator, count, estimatorScore))
       
    print('BaggingClassifier() Model Score = {}'.format(score))

heartDf = read_csv('heart.csv')
shape = heartDf.shape
print('Shape of Dataframe = {}'.format(shape))
printLine()
print('Sample of Dataframe :->')
print(heartDf.sample(10))
printLine()

yColName = 'target'
xColName = heartDf.columns.tolist()
xColName.remove(yColName)

print('XColName = {}'.format(xColName))
print('YColName = {}'.format(yColName))
printLine()

X_train, X_test, Y_train, Y_test = train_test_split(heartDf[xColName], heartDf[yColName], test_size=0.2, random_state=0)
trainShape = X_train.shape
print('Shape of training Data = {}'.format(trainShape))
printLine()

#Type 1 Standard Bagging -> With Data Resampling(With Replacement) & With All input features
print('For Type 1 -> Standard Bagging:')
baggClfModel = BaggingClassifier(estimator=SVC(), n_estimators=11, max_samples=0.4, max_features=1.0, bootstrap=True, bootstrap_features=False)
baggClfModel.fit(X_train, Y_train)
modelPerformance(baggClsObj=baggClfModel, X_test=X_test, Y_test=Y_test)
printLine()

#Type 2 Pasting Bagging -> Without Data Resampling(Without Replacement) & With All input features
print('For Type 2 -> Pasting Bagging:')
baggClfModel = BaggingClassifier(estimator=SVC(), n_estimators=11, max_samples=0.4, max_features=1.0, bootstrap=False, bootstrap_features=False)
baggClfModel.fit(X_train, Y_train)
modelPerformance(baggClsObj=baggClfModel, X_test=X_test, Y_test=Y_test)
printLine()

#Type 3 Random Subspace Bagging -> All training Data & With Random Subset of features
print('For Type 3 -> Random Subspace Bagging:')
baggClfModel = BaggingClassifier(estimator=SVC(), n_estimators=11, max_samples=1.0, max_features=0.7, bootstrap=False, bootstrap_features=True)
baggClfModel.fit(X_train, Y_train)
modelPerformance(baggClsObj=baggClfModel, X_test=X_test, Y_test=Y_test)
printLine()

#Type 4 Random Patches -> With Data Resampling(With Replacement) & With Random Subset of features
print('For Type 4 -> Random Patches:')
baggClfModel = BaggingClassifier(estimator=SVC(), n_estimators=11, max_samples=0.4, max_features=0.7, bootstrap=True, bootstrap_features=True)
baggClfModel.fit(X_train, Y_train)
modelPerformance(baggClsObj=baggClfModel, X_test=X_test, Y_test=Y_test)
printLine()