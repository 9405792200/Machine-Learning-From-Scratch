from pandas import read_csv, concat
from seaborn import scatterplot, countplot
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
from mlxtend.plotting import plot_decision_regions
from imblearn.over_sampling import SMOTE

def printLine():
    print('-----------------------------------------------------------------')

transDf = read_csv('transaction.csv')
print(transDf.sample(10))

X = transDf[['x1','x2']]
Y = transDf['label']

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2)
# ---------------------- RandomOverSampling --------------------
randOvSamp = SMOTE(random_state=0) #It adds Randomaly lineary interpolcate samples to minority class & match them with majority class
overSample_X_train, overSample_Y_train = randOvSamp.fit_resample(X_train, Y_train)

#----------------- LogisticRegression() model on original data -------------------------
logregModel = LogisticRegression()
logregModel.fit(X_train, Y_train)
pred = logregModel.predict(X_test)

#----------------- LogisticRegression() model on Over sample data -------------------------
overSamplelogregModel = LogisticRegression()
overSamplelogregModel.fit(overSample_X_train, overSample_Y_train)
overSample_pred = overSamplelogregModel.predict(X_test)

#-------combine test data & Plot Graph -----------------
trainDf = concat(objs=[X_train, Y_train], axis=1) 
overSampletrainDf = concat(objs=[overSample_X_train, overSample_Y_train], axis=1)

plt.subplot(1, 2, 1)
plt.title('Without SMOTE')
countplot(data=trainDf, x='label')
plt.subplot(1, 2, 2)
plt.title('With SMOTE ')
countplot(data=overSampletrainDf, x='label')
plt.show()
plt.subplot(1, 2, 1)
plt.title('Without SMOTE')
scatterplot(data=trainDf, x='x1', y='x2', hue='label')
plt.subplot(1, 2, 2)
plt.title('With SMOTE')
scatterplot(data=overSampletrainDf, x='x1', y='x2', hue='label')
plt.show()

#-------------------- classification metrics ---------------------------
cfsnMtrx = confusion_matrix(y_true=Y_test, y_pred =pred)
overSamplecfsnMtrx = confusion_matrix(y_true=Y_test, y_pred =overSample_pred)

disp = ConfusionMatrixDisplay(confusion_matrix=cfsnMtrx)
disp.plot()
plt.show()

disp = ConfusionMatrixDisplay(confusion_matrix=overSamplecfsnMtrx)
disp.plot()
plt.show()

plt.subplot(1, 2, 1)
plt.title('Without SMOTE')
plot_decision_regions(X_test.to_numpy(), Y_test.to_numpy(), clf=logregModel, legend=2)
plt.subplot(1, 2, 2)
plt.title('With SMOTE')
plot_decision_regions(overSample_X_train.to_numpy(), overSample_Y_train.to_numpy(), clf=overSamplelogregModel, legend=2)
plt.show()

print('Classification report on original data :->')
report = classification_report(y_true=Y_test, y_pred =pred)
print(report)
printLine()
print('Classification report on Over Sample data :->')
report = classification_report(y_true=Y_test, y_pred =overSample_pred)
print(report)
printLine()
