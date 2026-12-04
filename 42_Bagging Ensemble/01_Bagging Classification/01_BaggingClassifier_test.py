from pandas import read_csv, DataFrame
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

def printLine():
    print('----------------------------------------------------------------------------------------------------------------')

heartDf = read_csv('heart.csv')
shape = heartDf.shape
print('Shape of DataFrame = {}'.format(shape))
printLine()
print('Sample of DataFrame :->')
print(heartDf.sample(10))
printLine()

yCOlName = 'target'
xColName = heartDf.columns.tolist()
xColName.remove(yCOlName)
print('XColName = {}'.format(xColName))
print('YColName = {}'.format(yCOlName))
printLine()

X_train, X_test, Y_train, Y_test = train_test_split(heartDf[xColName], heartDf[yCOlName], test_size=0.2, random_state=0)
trainShape = X_train.shape
print('Trainig Data Shape = {}'.format(trainShape))
printLine()

#A Bagging classifier is an ensemble meta-estimator that fits base classifiers each on random subsets of the original dataset and 
#then aggregate their individual predictions (either by voting or by averaging) to form a final prediction. 
#Such a meta-estimator can typically be used as a way to reduce the variance of a black-box estimator (e.g., a decision tree), 
#by introducing randomization into its construction procedure and then making an ensemble out of it
bagClfModel = BaggingClassifier(estimator=DecisionTreeClassifier(), n_estimators=11, max_samples=0.4,oob_score=True) 
#Here create 11 estimator of DecisionTreeClassifier() which containg random 40% of training data to train model 
bagClfModel.fit(X_train, Y_train)
print('Classes in DataFrame = {}'.format(bagClfModel.classes_))
print('Model Feature Names In = {}'.format(bagClfModel.feature_names_in_.tolist()))
print('Base estimator Used = {}'.format(bagClfModel.estimator_))
print('Collection of estimators Used = {}'.format(bagClfModel.estimators_))
print('estimators samples Shape = {}'.format(bagClfModel.estimators_samples_[0].shape))
print('n features in = {}'.format(bagClfModel.n_features_in_))
print('n classes = {}'.format(bagClfModel.n_classes_))
print('Model oob score = {}'.format(bagClfModel.oob_score_)) #Score of the training dataset obtained using an out-of-bag estimate.
#This attribute exists only when oob_score is True.
printLine()

#----------------- Model score for each sub-estimators -----------------------
print('Collection Of Estimators Score :->')
count = 0
for estimator in bagClfModel.estimators_:
    count = count + 1
    estimatorPred = estimator.predict(X_test.to_numpy())
    estimatorScore = accuracy_score(y_true=Y_test, y_pred=estimatorPred)
    print('{} Model {} score = {}'.format(estimator, count, estimatorScore))
printLine()    
#----------------- Performance Matrix ----------------------------------------------
modelPred = bagClfModel.predict(X_test)
modelScore = accuracy_score(y_true=Y_test, y_pred=modelPred)
cnfMtrx = confusion_matrix(y_true=Y_test, y_pred=modelPred)
disp = ConfusionMatrixDisplay(confusion_matrix=cnfMtrx)
disp.plot()
plt.show()
print('BaggingClassifier() final Model Score = {}'.format(modelScore))
printLine()

#---------------- Query Point -----------------------------------------------
age=60
sex=0
cp=0
trestbps=100	
chol=400
fbs=0	
restecg=0	
thalach=122	
exang=0
oldpeak=1	
slope=1	
ca=0	
thal=2
testData = DataFrame(data=[[age,sex,cp,trestbps,chol,fbs,restecg,thalach,exang,oldpeak,slope,ca,thal]], 
                     columns=['age','sex','cp','trestbps','chol','fbs','restecg','thalach','exang','oldpeak','slope','ca','thal'])
print('Query Poiint :->')
print(testData)
print('Collection of Estimators Prediciton :->')
count = 0
for estimator in bagClfModel.estimators_:    
    count = count + 1
    y_pred_subEsti = estimator.predict(testData.to_numpy())    
    print('{} Model {} Prediciton = {}'.format(estimator, count, y_pred_subEsti[0]))
printLine()    
p_target = bagClfModel.predict(testData)
print('Final Heart Disease Result = {}'.format(p_target[0]))
printLine()