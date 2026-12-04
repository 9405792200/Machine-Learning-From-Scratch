from pandas import read_csv
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay
from imblearn.ensemble import BalancedRandomForestClassifier
import matplotlib.pyplot as plt

def printLine():
    print('-----------------------------------------------------------------')

transDf = read_csv('transaction.csv')
print(transDf.sample(10))
printLine()

X = transDf[['x1','x2']]
Y = transDf['label']

X_train, X_test, Y_train, Y_test = train_test_split(X,Y, test_size=0.2)

#A random forest classifier.
print('RandomForestClassifier model report :->')
randForClsf = RandomForestClassifier()
randForClsf.fit(X_train, Y_train)
ranForClsfPred = randForClsf.predict(X_test)
rancnfxMtrx = confusion_matrix(y_true = Y_test, y_pred =ranForClsfPred)
ranFrReport = classification_report(y_true = Y_test, y_pred =ranForClsfPred)
disp = ConfusionMatrixDisplay(rancnfxMtrx)
disp.plot()
plt.show()
print(ranFrReport)
printLine()

#A balanced random forest differs from a classical random forest by the fact that it will draw a bootstrap sample from the minority class 
#and sample with replacement the same number of samples from the majority class.
print('BalancedRandomForestClassifier model report :->')
balRandForClsf = BalancedRandomForestClassifier()
balRandForClsf.fit(X_train, Y_train)
balRanForClsfPred = balRandForClsf.predict(X_test)
balrancnfxMtrx = confusion_matrix(y_true = Y_test, y_pred =balRanForClsfPred)
balranFrReport = classification_report(y_true = Y_test, y_pred =balRanForClsfPred)
disp = ConfusionMatrixDisplay(balrancnfxMtrx)
disp.plot()
plt.show()
print(balranFrReport)