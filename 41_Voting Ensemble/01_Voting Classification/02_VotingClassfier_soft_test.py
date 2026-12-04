from pandas import read_csv, DataFrame
from sklearn.model_selection import train_test_split
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix,ConfusionMatrixDisplay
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

X_train, X_test, Y_train, Y_test = train_test_split(heartDf[xColName], heartDf[yCOlName], test_size=0.3, random_state=0)

#Sub estimator will be passed to VotingClassifier()
estimator = [('lr', LogisticRegression(max_iter=1000)),('gnb',GaussianNB()),('knn',KNeighborsClassifier())]

#Soft Voting/Majority Rule classifier for unfitted estimators.
votingClsModel = VotingClassifier(estimators=estimator, voting='soft') 
votingClsModel.fit(X_train, Y_train)
print('VotingClassifier classes in DataFrame = {}'.format(votingClsModel.classes_)) #The classes labels.
print('VotingClassifier used Estimators = {}'.format(votingClsModel.estimators_)) #The collection of fitted sub-estimators as defined in estimators.list of classifiers
print('VotingClassifier feature_names_in_ = {}'.format(votingClsModel.feature_names_in_.tolist())) #Names of features seen during fit
print('VotingClassifier named estimators = {}'.format(votingClsModel.named_estimators_))
printLine()
#----------------- Model score for each sub-estimators -----------------------
print('Sub Estimators Score :->')
for estimator in votingClsModel.estimators_:    
    y_pred_subEsti = estimator.predict(X_test)
    ModelScore = accuracy_score(y_true=Y_test, y_pred=y_pred_subEsti)
    print('{} Model Score = {}'.format(estimator, ModelScore))  
printLine()
#------------------performance matrics --------------------------------------
y_prediction_votEsti = votingClsModel.predict(X_test)    
score = accuracy_score(y_true=Y_test, y_pred=y_prediction_votEsti)
cnfMatrix = confusion_matrix(y_true=Y_test, y_pred=y_prediction_votEsti)
print('VotingClassifier() Model Score = {}'.format(score))
printLine()
disp = ConfusionMatrixDisplay(confusion_matrix=cnfMatrix)
disp.plot()
plt.show()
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
print('Sub Estimators Prediciton :->')
for estimator in votingClsModel.estimators_:    
    y_pred_prob = estimator.predict_proba(testData)    
    pretiction = estimator.predict(testData)
    print('{} Model Probability = {}'.format(estimator, y_pred_prob))
    print('{} Model Prediction  = {}'.format(estimator, pretiction[0]))
printLine()    
p_target = votingClsModel.predict(testData)
y_pred_probfinal = votingClsModel.predict_proba(testData)    
print('VotingClassifier() Model Probability = {}'.format(y_pred_probfinal))
print('Final Heart Disease Result = {}'.format(p_target[0]))
printLine()