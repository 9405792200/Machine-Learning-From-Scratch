from pandas import read_csv
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score, f1_score, classification_report, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

def printLine():
    print('--------------------------------------------------------------------------------------------------')

heartDf = read_csv('heart.csv')
shape = heartDf.shape 
print('Shape of DataFrame = {}'.format(shape))
printLine()
print(heartDf.sample(10))
printLine()

YcolName = 'target'
XcolName = heartDf.columns.tolist()
XcolName.remove(YcolName)
print('XcolName = {}'.format(XcolName))
print('YcolName = {}'.format(YcolName))
printLine()

logRegModel = LogisticRegression(max_iter=2000) #To create LogisticRegression() model object
logRegModel.fit(heartDf[XcolName], heartDf[YcolName])         #Train model with training data
Y_predict = logRegModel.predict(heartDf[XcolName])
print('Different Classes = {}'.format(logRegModel.classes_)) #A list of class labels known to the classifier.
print('Feature Names = {}'.format(logRegModel.feature_names_in_.tolist())) #Names of features seen during fit.
print('Coefficinet   = {}'.format(logRegModel.coef_.tolist())) #Coefficient of the features in the decision function.
print('Intercept     = {}'.format(logRegModel.intercept_.tolist()))#Intercept 
printLine()

#----- code for regression matrix ------------------------------------------------------------------
confMatrix = confusion_matrix(y_true=heartDf['target'], y_pred=Y_predict)   #Compute confusion matrix to evaluate the accuracy of a classification.
cnfDisp = ConfusionMatrixDisplay(confusion_matrix=confMatrix, display_labels=logRegModel.classes_) #Confusion Matrix visualization.
cnfDisp.plot()
plt.show()

modelAccuScore = accuracy_score(y_true=heartDf[YcolName], y_pred=Y_predict) #To get accuracy of model 
precesionScore = precision_score(y_true=heartDf[YcolName], y_pred=Y_predict) #Compute the precision score.
recallScore = recall_score(y_true=heartDf[YcolName], y_pred = Y_predict) #Compute the recall score.
f1Score = f1_score(y_true=heartDf[YcolName], y_pred = Y_predict) #The F1 score can be interpreted as a harmonic mean of the precision and recall
stringClassificationReport = classification_report(y_true=heartDf[YcolName], y_pred = Y_predict) #Build a text report showing the main classification metrics.
print('Accuracy Score = {}'.format(modelAccuScore))
print('Precision Score = {}'.format(precesionScore))
print('Recall Score = {}'.format(recallScore))
print('F1 Score = {}'.format(f1Score))
printLine()
print(stringClassificationReport)
printLine()
