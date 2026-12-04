from pandas import read_csv
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression 
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, accuracy_score, precision_score, recall_score, f1_score, classification_report
import matplotlib.pyplot as plt

def printLine():
    print('------------------------------------------------------------------------------------------')
    
irisDf = read_csv('iris.csv')
shape = irisDf.shape 
print('Shape of DataFrame = {}'.format(shape))
printLine()

#Code for label encoder to convert target ['setosa' 'versicolor' 'virginica'] to [0,1,2]
labEncObj = LabelEncoder()
irisDf['target'] = labEncObj.fit_transform(irisDf['target'])
print('classes of label Encode = {}'.format(labEncObj.classes_))
printLine()

print(irisDf.sample(10))
printLine()

YcolName = 'target'
XcolName = irisDf.columns.tolist()
XcolName.remove(YcolName)
print('XcolName = {}'.format(XcolName))
print('YcolName = {}'.format(YcolName))
printLine()

#--------------- LogisticRegression() Model --------------------------------------------------
logRegModel = LogisticRegression(max_iter=500)
logRegModel.fit(irisDf[XcolName], irisDf[YcolName])
y_prediction = logRegModel.predict(irisDf[XcolName])
print('Different Classes = {}'.format(logRegModel.classes_)) #A list of class labels known to the classifier.
print('Feature Names = {}'.format(logRegModel.feature_names_in_.tolist())) #Names of features seen during fit.
print('Coefficinet   = {}'.format(logRegModel.coef_.tolist())) #Coefficient of the features in the decision function.
print('Intercept     = {}'.format(logRegModel.intercept_.tolist()))#Intercept 
printLine()
#-------------------------- Regression matrics ---------------------------------------------------
confMatrix = confusion_matrix(y_true = irisDf[YcolName], y_pred = y_prediction)
disp = ConfusionMatrixDisplay(confusion_matrix=confMatrix, display_labels=labEncObj.classes_)
disp.plot()
plt.show()

accuracyScore = accuracy_score(y_true = irisDf['target'], y_pred=y_prediction)
precisionScore = precision_score(y_true = irisDf['target'], y_pred=y_prediction, average=None)
recallScore = recall_score(y_true = irisDf['target'], y_pred=y_prediction, average=None)
f1Score = f1_score(y_true = irisDf['target'], y_pred=y_prediction, average=None)

print('Accuracy score = {}'.format(accuracyScore))
print('precision score = {}'.format(precisionScore))
print('recall score = {}'.format(recallScore))
print('f1 score = {}'.format(recallScore))
printLine()

stringClsReport = classification_report(y_true = irisDf['target'], y_pred=y_prediction, target_names=labEncObj.classes_)#Build a text report showing the main classification metrics.
print(stringClsReport)
printLine()
