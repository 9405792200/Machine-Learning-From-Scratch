from pandas import read_csv, DataFrame
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import BernoulliNB
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

def printLine():
    print('--------------------------------------------------------------------------------------------------------------------------')

heartDf = read_csv('heart.csv')
dupCount = heartDf.duplicated().sum()
print('Duplicate Record Count = {}'.format(dupCount))

heartDf = heartDf.drop_duplicates()
dupCount = heartDf.duplicated().sum()
print('Duplicate Record Count After Drop Duplicate = {}'.format(dupCount))
printLine()

print('Sample Record :->')
print(heartDf.sample(10))
printLine()

yColName = 'target'
xColName = heartDf.columns.tolist()
xColName.remove(yColName)

print('XColName = {}'.format(xColName))
print('yColName = {}'.format(yColName))
printLine()

X_train, X_test, Y_train, Y_test = train_test_split(heartDf[xColName], heartDf[yColName], test_size=0.2, random_state=0)

#--------------------- Model -----------------------------------
# BernoulliNB is designed for binary/boolean features.
bernoulliNBModel = BernoulliNB()
bernoulliNBModel.fit(X_train, Y_train)
y_prediction = bernoulliNBModel.predict(X_test)
print('Class Count = {}'.format(bernoulliNBModel.class_count_))
print('classes = {}'.format(bernoulliNBModel.classes_))
print('feature_names_in  = {}'.format(bernoulliNBModel.feature_names_in_.tolist()))
print(dir(bernoulliNBModel))
printLine()
#--------------------- Model performance -------------------------
modelScore = accuracy_score(y_true=Y_test, y_pred=y_prediction)
cnfMtrx = confusion_matrix(y_true=Y_test, y_pred=y_prediction)
print('bernoulliNBModel() Model Score = {}'.format(modelScore))
disp = ConfusionMatrixDisplay(confusion_matrix=cnfMtrx, display_labels=bernoulliNBModel.classes_)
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
                     columns=bernoulliNBModel.feature_names_in_.tolist()
                    )

print('Query Test Data :->')
print(testData)
printLine()

pred = bernoulliNBModel.predict(testData)
print('Final BernoulliNB() Model Prediction = {}'.format(pred[0]))
printLine()