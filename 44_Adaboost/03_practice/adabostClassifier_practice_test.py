from pandas import read_csv
from sklearn.model_selection import train_test_split
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

def printLine():
    print('-------------------------------------------------------------------------------------------')

irisDf = read_csv('iris.csv')
shapeDf = irisDf.shape
print('Shape of DataFrame = {}'.format(shapeDf))
printLine()
print('Sample Data:->')
print(irisDf.sample(10))
printLine()

yColName = 'target'
xColName = irisDf.columns.tolist()
xColName.remove(yColName)
print('XColName = {}'.format(xColName))
print('YColName = {}'.format(yColName))
printLine()

X_train, X_test, Y_train, Y_test = train_test_split(irisDf[xColName], irisDf[yColName], test_size=0.3)

adaBoostClsModel = AdaBoostClassifier(n_estimators=10   )
adaBoostClsModel.fit(X_train, Y_train)
y_pred = adaBoostClsModel.predict(X_test)
print('Classes = {}'.format(adaBoostClsModel.classes_))
print('Estimator = {}'.format(adaBoostClsModel.estimator_))
print('Estimators = {}'.format(adaBoostClsModel.estimators_))
print('Estimator Weights = {}'.format(adaBoostClsModel.estimator_weights_.tolist()))
print('Estimator Erros = {}'.format(adaBoostClsModel.estimator_errors_.tolist()))
print('Feature names = {}'.format(adaBoostClsModel.feature_names_in_.tolist()))
print('Feature import = {}'.format(adaBoostClsModel.feature_importances_.tolist()))
printLine()

score = accuracy_score(y_true=Y_test, y_pred = y_pred)
print('Model score = {}'.format(score))
printLine()

cnf_mtrx = confusion_matrix(y_true=Y_test, y_pred = y_pred)
disp  = ConfusionMatrixDisplay(confusion_matrix=cnf_mtrx, display_labels= adaBoostClsModel.classes_)
disp.plot()
plt.show() 