from pandas import read_csv, concat
from seaborn import scatterplot, countplot
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
from mlxtend.plotting import plot_decision_regions
from imblearn.under_sampling import RandomUnderSampler

def printLine():
    print('-----------------------------------------------------------------')

transDf = read_csv('transaction.csv')
print(transDf.sample(10))

X = transDf[['x1','x2']]
Y = transDf['label']

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2)
# ---------------------- RandomUnderSampling --------------------
randUnSamp = RandomUnderSampler(random_state=0) #Randomaly remove samples from majority class & match them with minority class
underSample_X_train, underSample_Y_train = randUnSamp.fit_resample(X_train, Y_train)

#----------------- LogisticRegression() model on original data -------------------------
logregModel = LogisticRegression()
logregModel.fit(X_train, Y_train)
pred = logregModel.predict(X_test)

#----------------- LogisticRegression() model on UnderSample data -------------------------
underSamplelogregModel = LogisticRegression()
underSamplelogregModel.fit(underSample_X_train, underSample_Y_train)
underSample_pred = underSamplelogregModel.predict(X_test)

#-------combine test data & Plot Graph -----------------
trainDf = concat(objs=[X_train, Y_train], axis=1) 
underSampletrainDf = concat(objs=[underSample_X_train, underSample_Y_train], axis=1)

plt.subplot(1, 2, 1)
plt.title('Without Random Under Sample')
countplot(data=trainDf, x='label')
plt.subplot(1, 2, 2)
plt.title('With Random Under Sample')
countplot(data=underSampletrainDf, x='label')
plt.show()
plt.subplot(1, 2, 1)
plt.title('Without Random Under Sample')
scatterplot(data=trainDf, x='x1', y='x2', hue='label')
plt.subplot(1, 2, 2)
plt.title('With Random Under Sample')
scatterplot(data=underSampletrainDf, x='x1', y='x2', hue='label')
plt.show()

#-------------------- classification metrics ---------------------------
cfsnMtrx = confusion_matrix(y_true=Y_test, y_pred =pred)
underSamplecfsnMtrx = confusion_matrix(y_true=Y_test, y_pred =underSample_pred)

disp = ConfusionMatrixDisplay(confusion_matrix=cfsnMtrx)
disp.plot()
plt.show()

disp = ConfusionMatrixDisplay(confusion_matrix=underSamplecfsnMtrx)
disp.plot()
plt.show()

plt.subplot(1, 2, 1)
plt.title('Without Random Under Sample')
plot_decision_regions(X_train.to_numpy(), Y_train.to_numpy(), clf=logregModel, legend=2)
plt.subplot(1, 2, 2)
plt.title('With Random Under Sample')
plot_decision_regions(underSample_X_train.to_numpy(), underSample_Y_train.to_numpy(), clf=underSamplelogregModel, legend=2)
plt.show()

print('Classification report on original data :->')
report = classification_report(y_true=Y_test, y_pred =pred)
print(report)
printLine()
print('Classification report on Under Sample data :->')
report = classification_report(y_true=Y_test, y_pred =underSample_pred)
print(report)
printLine()
