from pandas import read_csv, DataFrame
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

def printLine():
    print('-----------------------------------------------------------------------------------------------')

heartDf = read_csv('heart.csv')
print('Sample Data :->')
print(heartDf.sample(10))
printLine()
dupCount = heartDf.duplicated().sum()
print('Duplicate Record Count = {}'.format(dupCount))
heartDf = heartDf.drop_duplicates()
dupCount = heartDf.duplicated().sum()
print('Duplicate Record Count After Remove = {}'.format(dupCount))
printLine()
shapeDf = heartDf.shape
print('Shape of DataFrame = {}'.format(shapeDf))
printLine()

yColName = 'target'
xColName = heartDf.columns.tolist()
xColName.remove(yColName)
print('XColName = {}'.format(xColName))
print('YColName = {}'.format(yColName))
printLine()

X_train, X_test, Y_train, Y_test = train_test_split(heartDf[xColName], heartDf[yColName], test_size=0.2, random_state=0)

baseEst = [('lr', LogisticRegression(max_iter=2000)), ('dtc',DecisionTreeClassifier()), ('svc', SVC())]
#Stack of estimators with a final classifier.
#Stacked generalization consists in stacking the output of individual estimator and use a classifier to compute the final prediction. 
#Stacking allows to use the strength of each individual estimator by using their output as input of a final estimator.
stcClfModel = StackingClassifier(estimators=baseEst, final_estimator=RandomForestClassifier(), cv=10)
stcClfModel.fit(X_train, Y_train)
y_pred = stcClfModel.predict(X_test)
print('Classes in DataFrame = {}'.format(stcClfModel.classes_))
print('Input Feature Names = {}'.format(stcClfModel.feature_names_in_.tolist()))
print('Base Estimators = {}'.format(stcClfModel.estimators_))
print('Final Estimators = {}'.format(stcClfModel.final_estimator_))
print('Named Estimators = {}'.format(stcClfModel.named_estimators_))
printLine()
#-------------------------- Model performance ------------------------------------
for baseEstimator in stcClfModel.estimators_:
    baseEst_pred = baseEstimator.predict(X_test)
    baseScore = accuracy_score(y_true=Y_test, y_pred=baseEst_pred)
    print('{} Model Score = {}'.format(baseEstimator,baseScore)) 
printLine()

score = accuracy_score(y_true=Y_test, y_pred=y_pred)
cnfMtrx = confusion_matrix(y_true=Y_test, y_pred=y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cnfMtrx)
disp.plot()
plt.show()
print('StackingClassifier() Final Model Score = {}'.format(score))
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
printLine()

for baseEstimator in stcClfModel.estimators_:
    basePred = baseEstimator.predict(testData)
    print('Model {} Prediction = {}'.format(baseEstimator, basePred[0]))

stcPred = stcClfModel.predict(testData)
print('Final StackingClassifier() Model Prediction = {}'.format(stcPred[0]))
printLine()