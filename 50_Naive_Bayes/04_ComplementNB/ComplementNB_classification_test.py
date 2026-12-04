from pandas import read_csv, DataFrame
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

def printLine():
    print('---------------------------------------------------------------------------------------')

irisDf = read_csv('iris.csv')
dupCount = irisDf.duplicated().sum()
print('Duplicate Record Count = {}'.format(dupCount))

irisDf = irisDf.drop_duplicates()
dupCount = irisDf.duplicated().sum()
print('Duplicate Record Count After Drop Duplicate = {}'.format(dupCount))
printLine()

print('Sample Record :->')
print(irisDf.sample(10))
printLine()

yColName = 'target'
xColName = irisDf.columns.tolist()
xColName.remove(yColName)

print('XColName = {}'.format(xColName))
print('yColName = {}'.format(yColName))
printLine()

X_train, X_test, Y_train, Y_test = train_test_split(irisDf[xColName], irisDf[yColName], test_size=0.2, random_state=0)

#--------------------- Model -----------------------------------
#The Complement Naive Bayes classifier was designed to correct the “severe assumptions” made by the standard Multinomial Naive Bayes classifier. 
#It is particularly suited for imbalanced data sets.
compNBModel = ComplementNB()
compNBModel.fit(X_train, Y_train)
y_prediction = compNBModel.predict(X_test)
print('Class Count = {}'.format(compNBModel.class_count_))
print('classes = {}'.format(compNBModel.classes_))
print('feature_names_in  = {}'.format(compNBModel.feature_names_in_.tolist()))
printLine()
#--------------------- Model performance -------------------------
modelScore = accuracy_score(y_true=Y_test, y_pred=y_prediction)
cnfMtrx = confusion_matrix(y_true=Y_test, y_pred=y_prediction)
print('compNBModel() Model Score = {}'.format(modelScore))
disp = ConfusionMatrixDisplay(confusion_matrix=cnfMtrx, display_labels=compNBModel.classes_)
disp.plot()
plt.show()
printLine()

#-------------------- Query Point --------------------------------
sepal_length = 5
sepal_width = 3.5
petal_length = 1.3
petal_width  = 0.3

testData = DataFrame(data=[[sepal_length, sepal_width, petal_length, petal_width]], columns=compNBModel.feature_names_in_.tolist())
print('test Data ->')
print(testData)
mPred = compNBModel.predict(testData)
print('Prediction For Test Data = {}'.format(mPred[0]))
printLine()