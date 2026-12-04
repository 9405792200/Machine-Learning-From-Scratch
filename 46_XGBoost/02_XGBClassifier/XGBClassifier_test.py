from pandas import read_csv, DataFrame
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

def printLine():
    print('---------------------------------------------------------------------------------------------------')

heartDf = read_csv('heart.csv')
print('Sample Data :->')
print(heartDf.sample(10))
printLine()

yColName = 'target'
xColName = heartDf.columns.tolist()
xColName.remove(yColName)

print('XColName = {}'.format(xColName))
print('YColName = {}'.format(yColName))
printLine()

X_train, X_test, Y_train, Y_test = train_test_split(heartDf[xColName], heartDf[yColName], test_size=0.3, random_state=0)

#------------------ Model() ---------------------------------------
xgbClsModel = XGBClassifier(n_estimators=100)
xgbClsModel.fit(X_train, Y_train)
y_pred = xgbClsModel.predict(X_test)
print('Classes in DataFrame = {}'.format(xgbClsModel.classes_))
featImp = dict(zip(xgbClsModel.feature_names_in_.tolist(), xgbClsModel.feature_importances_.tolist()))
print('Feature Importance :->')
print(featImp)
print('Intercept = {}'.format(xgbClsModel.intercept_))
#------------------------ Performance of Model -----------------------
modelScore = accuracy_score(y_true=Y_test, y_pred=y_pred)
clfReport = classification_report(y_true=Y_test, y_pred=y_pred)
cnfMtrx = confusion_matrix(y_true=Y_test, y_pred=y_pred)
print('XGBClassifier() Model Score = {}'.format(modelScore))
print('Classification Report =>')
print(clfReport)
disp = ConfusionMatrixDisplay(cnfMtrx)
disp.plot() 
plt.show()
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
heartIssue = xgbClsModel.predict(testData)
print('Final Prediction Heart Issue = {}'.format(heartIssue[0]))
printLine()