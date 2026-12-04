from pandas import read_csv, DataFrame
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score 

def printLine():
    print('---------------------------------------------------------------------------------------------')

heartDf = read_csv('heart.csv')
shapeDf = heartDf.shape
dupRecCount = heartDf.duplicated().sum()
print('Duplicate Record Count = {} '.format(dupRecCount))
print('Shape of DataFrame = {}'.format(shapeDf))
printLine()
print('Sample Data :->')
print(heartDf.sample(10))
printLine()

yColName = 'target' 
xColName = heartDf.columns.tolist()
xColName.remove(yColName)
print('XColName = {}'.format(xColName))
print('YColName = {}'.format(yColName))
printLine()

X_train, X_test, Y_train, Y_test = train_test_split(heartDf[xColName], heartDf[yColName], test_size=0.3)

svcModel = SVC(kernel='linear')
svcModel.fit(X_train, Y_train)
y_predction = svcModel.predict(X_test)
print('Classes in DataFrame = {}'.format(svcModel.classes_))
print('Feature Name In = {}'.format(svcModel.feature_names_in_.tolist()))
print('Feature Weigth = {}'.format(svcModel.coef_.tolist()))
print('Intercept = {}'.format(svcModel.intercept_))
print('Fit status = {}'.format(svcModel.fit_status_))
printLine()
#------------------------ Model score ------------------------------------------------------
score = accuracy_score(y_true = Y_test, y_pred = y_predction)
print('SVC() Model Score = {}'.format(score))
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

pred = svcModel.predict(testData)
print('Final SVC() Model Prediction = {}'.format(pred[0]))
printLine()