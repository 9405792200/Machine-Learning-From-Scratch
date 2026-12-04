from pandas import read_csv
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay, classification_report   
from mlxtend.plotting import plot_decision_regions                                                             
import matplotlib.pyplot as plt

def printLine():
    print('---------------------------------------------------------------------')

#------------- Read csv file --------------------------------
socialNetDf = read_csv('Social_Network_Ads.csv', usecols=['Age','EstimatedSalary','Purchased'])
shape = socialNetDf.shape
print('Shape of DataFrame = {}'.format(shape))
printLine()

#------------- Null Information ------------------------------
nullDfInfo = socialNetDf.isnull().sum().reset_index()
nullDfInfo.columns = ['Col Name','Count']
print('Null DataFrame Information :->')
print(nullDfInfo)
printLine()

#------------- Display Sample Data ------------------------------
print('Sample Data :->')
print(socialNetDf.sample(10))
printLine()

#----------------------- Identify target name & feature name -------------------------
YcolName = 'Purchased'
XcolName = socialNetDf.columns.tolist()
XcolName.remove(YcolName)
print('XcolName = {}'.format(XcolName))
print('YcolName = {}'.format(YcolName))
printLine()

#-------------------------- Split data in training & testing -------------------------------
X_train, X_test, Y_train, Y_test = train_test_split(socialNetDf[XcolName], socialNetDf[YcolName], test_size=0.3, random_state=0)

#------------------------- DecisionTreeClassifier() model --------------------------------------- 
decTreeClsObj = DecisionTreeClassifier(criterion='entropy') #Create DecisionTreeClassifier() object
decTreeClsObj.fit(X_train, Y_train)                         #Train model
y_prediction = decTreeClsObj.predict(X_test)                #Predict model result 
print('Classes in DataFrame = {}'.format(decTreeClsObj.classes_)) #classes_ return target classes
print('Feature names in = {}'.format(decTreeClsObj.feature_names_in_.tolist())) #feature_names_in_  return input feature name used during model training
print('Feature importances = {}'.format(decTreeClsObj.feature_importances_.tolist())) #feature_importances_ return importances of feature
print('Depth of Decision Tree = {}'.format(decTreeClsObj.get_depth())) #Return the depth of the decision tree.
print('No.of Leaves of the decision tree = {}'.format(decTreeClsObj.get_n_leaves()))#Return the number of leaves of the decision tree.

#------------------------------ Performance metrics -----------------------------------------------
modelScore = accuracy_score(y_true=Y_test, y_pred=y_prediction)
print('DecisionTreeClassifier Model Score = {}'.format(modelScore))
printLine()
print('Classification Report :->')
report = classification_report(y_true=Y_test, y_pred=y_prediction)
print(report)
printLine()
confMatrix = confusion_matrix(y_true=Y_test, y_pred=y_prediction)
cfmatrixDisp = ConfusionMatrixDisplay(confusion_matrix=confMatrix, display_labels=decTreeClsObj.classes_)
cfmatrixDisp.plot()
plt.title('Confusion Matrix')
plt.show()

#-------------------- Plot decision tree ----------------------------------------------
plot_tree(decision_tree=decTreeClsObj, feature_names=decTreeClsObj.feature_names_in_.tolist())
plt.show()

#-------------------- Plot decision regions ----------------------------------------------
plot_decision_regions(socialNetDf[XcolName].to_numpy(), socialNetDf[YcolName].to_numpy(), clf=decTreeClsObj)
plt.xlabel('Age')
plt.ylabel('EstimatedSalary')
plt.title('Decision tree on Social_Network_Ads DataFrame')
plt.show()