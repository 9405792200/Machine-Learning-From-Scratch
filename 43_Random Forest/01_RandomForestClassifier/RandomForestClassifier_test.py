from pandas import read_csv, DataFrame
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

def printLine():
    print('-------------------------------------------------------------------------------------------------------------------------------')

heartDf = read_csv('heart.csv')
shape = heartDf.shape
print('Shape of DataFrame = {}'.format(shape))
printLine()
print('Sample In DataFrame:->')
print(heartDf.sample(10))
printLine()

yColName = 'target'
xColName = heartDf.columns.tolist()
xColName.remove(yColName)
print('XColName = {}'.format(xColName))
print('YColName = {}'.format(yColName))
printLine()

#-------------- Split DataFrame into training & testing DataFrame --------------------------------------------------
X_train, X_test, Y_train, Y_test = train_test_split(heartDf[xColName], heartDf[yColName], test_size=0.2, random_state=0)
trainShape = X_train.shape
print('Shape of Training Df = {}'.format(trainShape))
printLine()

#-------------- Model Training -----------------------------------------------------
#A random forest classifier.
#A random forest is a meta estimator that fits a number of decision tree classifiers on various sub-samples of the dataset 
#and uses averaging to improve the predictive accuracy and control over-fitting
ranForClfModel = RandomForestClassifier(n_estimators=11)
ranForClfModel.fit(X_train, Y_train)
print('Classes in DataFrame = {}'.format(ranForClfModel.classes_))
print('Estimator Name = {}'.format(ranForClfModel.estimator_))
print('Estimators Name = {}'.format(ranForClfModel.estimators_))
print('Estimator Samples Shape = {}'.format(ranForClfModel.estimators_samples_[0].shape))
featureImpDict = dict(zip(ranForClfModel.feature_names_in_.tolist(), ranForClfModel.feature_importances_.tolist()))
print('Feature Importance :->')
print(featureImpDict)
printLine()

#-------------------- model performance ---------------------------------------------
y_prediction = ranForClfModel.predict(X_test)
modelScore = accuracy_score(y_true = Y_test, y_pred = y_prediction)
print('RandomForestClassifier() Final Model Score = {}'.format(modelScore))
printLine()

count = 0
for estimator in ranForClfModel.estimators_:
    count = count + 1
    estPred = estimator.predict(X_test.to_numpy())
    score = accuracy_score(y_true=Y_test, y_pred=estPred)
    print('Model = {} Score = {} Count = {}'.format(estimator, score, count))

printLine()
#------------------ Query Point ----------------------------------------------------------
age = 50
sex	= 0
cp = 0
trestbps = 110		 
chol = 254
fbs = 0
restecg = 0 
thalach	=  159
exang = 0
oldpeak = 0  
slope = 2
ca = 0
thal = 2 

testData = DataFrame(data=[[age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal]], 
                     columns=['age','sex','cp','trestbps','chol','fbs','restecg','thalach','exang','oldpeak','slope','ca','thal']
                    )

print('Query Test Data :->')
print(testData)
heartIssue = ranForClfModel.predict(testData)
print('Final Prediction Heart Issue = {}'.format(heartIssue[0]))
printLine()

count = 0
for estimator in ranForClfModel.estimators_:
    count = count + 1
    estPred = estimator.predict(testData.to_numpy())    
    print('Model = {} Prediction = {} Count = {}'.format(estimator, estPred[0], count))

printLine()