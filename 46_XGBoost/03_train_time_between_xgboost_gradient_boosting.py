from pandas import read_csv
from time import time
from sklearn.ensemble import GradientBoostingClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score 

def printLine():
    print('---------------------------------------------------------------------------------------------------')

heartDf = read_csv('heart.csv')
shapeDf = heartDf.shape
print('Shape of DataFrame = {}'.format(shapeDf))
printLine()
print('Sample Data :->')
print(heartDf.sample(10))
printLine()

yCOlName = 'target'
xColName = heartDf.columns.tolist()
xColName.remove(yCOlName)

print('XColName = {}'.format(xColName))
print('YCOlName = {}'.format(yCOlName))
printLine()

time1 = time()
grdBstClfModel = GradientBoostingClassifier()
grdBstClfModel.fit(heartDf[xColName], heartDf[yCOlName])
y_predGrd = grdBstClfModel.predict(heartDf[xColName]) 
score = accuracy_score(y_true=heartDf[yCOlName], y_pred=y_predGrd)
time2 = time()
print('GradientBoostingClassifier() Training Time = {}'.format(time2 - time1))
print('GradientBoostingClassifier() Model Score = {}'.format(score))
printLine()

time3 = time()
xgbClfModel = XGBClassifier(n_estimators=100)
xgbClfModel.fit(heartDf[xColName], heartDf[yCOlName])
y_predxgb = xgbClfModel.predict(heartDf[xColName]) 
score = accuracy_score(y_true=heartDf[yCOlName], y_pred=y_predxgb)
time4 = time()
print('XGBClassifier() Training Time = {}'.format(time4 - time3))
print('XGBClassifier() Model Score = {}'.format(score))
printLine()

#Note:-> Trainig time is less for XGBClassifier() 