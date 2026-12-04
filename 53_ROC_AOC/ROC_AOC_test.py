from pandas import read_csv
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib.pyplot as plt
from numpy import argmax

def printLine():
    print('-----------------------------------------------------------------------------')

heartDf = read_csv('heart.csv')
shape = heartDf.shape
print(heartDf.sample(10))
print('Shape of DataFrame = {}'.format(shape))
printLine()

Y = 'target'
X = heartDf.columns.tolist()
X.remove(Y)
print('Input Features = {}'.format(X))
print('Target = {}'.format(Y))
printLine()

X = heartDf[X]
Y = heartDf[Y]

X_train, X_test, Y_train, Y_test = train_test_split(X,Y, test_size=0.2)
#------------ Train LogisticRegression() model ---------------------------
logRegModel = LogisticRegression(max_iter=2000)
logRegModel.fit(X_train, Y_train)
prediction = logRegModel.predict(X_test)
probPrediction = logRegModel.predict_proba(X_test)[:,1]

score = logRegModel.score(X_test, Y_test)
print('LogisticRegression() model score = {}'.format(score * 100))

#Compute Receiver operating characteristic (ROC).
fpr, tpr, thresholds = roc_curve(y_true=Y_test, y_score=probPrediction)

#To get optimum value of Threshold
optimumIndex = argmax(tpr - fpr) #used to return the index of the maximum value along a specified axis in an array, not the value itself. 
optimalThrs =  thresholds[optimumIndex]
print('Optimum thresholds = {}'.format(optimalThrs))
printLine()

#Compute Area Under the Receiver Operating Characteristic Curve (ROC AUC) from prediction scores.
aucScore = roc_auc_score(y_true=Y_test, y_score=probPrediction)
print('AOC score = {}'.format(aucScore))
printLine()

plt.plot(fpr, tpr)
plt.xlabel('False Positive Rate(FPR)')
plt.ylabel('True Positive Rate(TPR)')
plt.title('ROC Curve & AUC score={}'.format(aucScore))
plt.show()

