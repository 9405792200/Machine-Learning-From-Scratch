from pandas import read_csv, DataFrame
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report
from mlxtend.plotting import plot_decision_regions
import matplotlib.pyplot as plt
from numpy import set_printoptions

set_printoptions(suppress=True) #To suppress scientific notation 
def printLine():
    print('-----------------------------------------------------------------------------------')
    
irsiDf = read_csv('iris.csv', usecols=['sepal length (cm)','sepal width (cm)','target'])
shape = irsiDf.shape
print('Shape of DataFrame = {}'.format(shape))
printLine()
print(irsiDf.sample(10))
printLine()

#-------- Encode target as numeric ---------------------------
lblEncoderObj = LabelEncoder()
irsiDf['target'] = lblEncoderObj.fit_transform(irsiDf['target'])
print('Different Classes = {}'.format(lblEncoderObj.classes_))
printLine()
print('After Encoding Target :->')
print(irsiDf.sample(10))
printLine()

yCOlName = 'target'
xColName = irsiDf.columns.tolist()
xColName.remove(yCOlName)
print('Feature Name = {}'.format(xColName))
print('Target Name = {}'.format(yCOlName))
printLine()

#---------------- Create & train LogisticRegression() model --------------------------
logRegModel = LogisticRegression()
logRegModel.fit(irsiDf[xColName], irsiDf[yCOlName])
print('LogisticRegression() Model output :->')
print('Feature Name = {}'.format(logRegModel.feature_names_in_))
print('Classes      = {}'.format(logRegModel.classes_))
print('Coefficient  = {}'.format(logRegModel.coef_.tolist())) #Per class list of coefficient. Size of list will be same as number of input feature 
print('Intercept    = {}'.format(logRegModel.intercept_.tolist()))
printLine()
#--------------------- Test Sample -------------------------------------------------------
print('Test data ->')
sepal_length_cm = 6.9
sepal_width_cm  = 3.2
testDf = DataFrame(data=[[sepal_length_cm, sepal_width_cm]], columns=['sepal length (cm)','sepal width (cm)'])
p_probability = logRegModel.predict_proba(testDf) #The returned estimates for all classes are ordered by the label of classes using softmax logistic regression 
p_class = logRegModel.predict(testDf) #Predict class labels for samples in X
print('Probability of each Class = {}'.format(p_probability))
printLine()
print('Test DataFrame = {}'.format(testDf))
print('Predicted Class = {}'.format(lblEncoderObj.classes_[p_class]))
printLine()
#------------------------ confusion_matrix ----------------------------------------
cfMatrix = confusion_matrix(y_true = irsiDf['target'], y_pred=logRegModel.predict(irsiDf[xColName]))
disp = ConfusionMatrixDisplay(confusion_matrix=cfMatrix, display_labels=lblEncoderObj.classes_)
disp.plot()
plt.show()
report = classification_report(y_true = irsiDf['target'], y_pred=logRegModel.predict(irsiDf[xColName]))
print(report)
printLine()
#----------------------------- plot_decision_regions --------------------------------------
pltDecReg = plot_decision_regions(X=irsiDf[xColName].to_numpy(), y=irsiDf[yCOlName].to_numpy(), clf=logRegModel)
pltDecReg.plot()
plt.xlabel('sepal length (cm)')
plt.ylabel('sepal width (cm)')
plt.title('Decision Boundary of Logistic Regression')
plt.show()