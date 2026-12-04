from pandas import read_csv, DataFrame
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

def printLine():
    print('------------------------------------------------------------------------------------------------------------------')

heartDf = read_csv('heart.csv')
shapeDf = heartDf.shape
print('Shape of DataFrame = {}'.format(shapeDf))
printLine()

print('Sample Data :->')
print(heartDf.sample(10))
printLine()

yColName = 'target'
xColName = heartDf.columns.tolist()
xColName.remove(yColName)
print('XColName = {}'.format(xColName))
print('YColName = {}'.format(yColName))
printLine()

X_train, X_test, Y_train, Y_test = train_test_split(heartDf[xColName], heartDf[yColName], test_size=0.3, random_state=0)

#------------------------ GradientBoostingClassifier() -------------------------------------------------------------------
#This algorithm builds an additive model in a forward stage-wise fashion; 
#it allows for the optimization of arbitrary differentiable loss functions.In each stage n_classes_ regression trees are fit on the negative gradient of the loss function, 
#e.g. binary or multiclass log loss. Binary classification is a special case where only a single regression tree is induced.
grdBoostClsModel = GradientBoostingClassifier(n_estimators=10, max_depth=5)
grdBoostClsModel.fit(X_train, Y_train)
y_prediction = grdBoostClsModel.predict(X_test)
print('classes in DataFrame = {}'.format(grdBoostClsModel.classes_))
print('Collection of Sub estimator = {}'.format(grdBoostClsModel.estimators_.tolist()))
featNameImp = dict(zip(grdBoostClsModel.feature_names_in_.tolist(), grdBoostClsModel.feature_importances_.tolist()))
print('Feature Importance :->')
print(featNameImp)
print('Tha Loss Of Model = {}'.format(grdBoostClsModel.train_score_.tolist()))#The i-th score train_score_[i] is the loss of the model at iteration i on the in-bag sample. 
print('n_estimators = {}'.format(grdBoostClsModel.n_estimators_))
printLine()
#-------------------- Model performance ----------------------------------------------------
score = accuracy_score(y_true=Y_test, y_pred=y_prediction)
print('GradientBoostingClassifier()final  Model Score = {}'.format(score))
printLine()
cnfMatrix = confusion_matrix(y_true=Y_test, y_pred=y_prediction)
disp = ConfusionMatrixDisplay(confusion_matrix=cnfMatrix)
disp.plot()
plt.show()
#------------------ Query Point ----------------------------------------------------------
age = 50
sex	= 0
cp = 0
trestbps = 110		 
chol = 254
fbs = 0
restecg = 0 
thalach	=  159
exang = 0
oldpeak = 0  
slope = 2
ca = 0
thal = 2 

testData = DataFrame(data=[[age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal]], 
                     columns=['age','sex','cp','trestbps','chol','fbs','restecg','thalach','exang','oldpeak','slope','ca','thal']
                    )

print('Collection of Estimators Prediciton :->')
count = 0
for estimator in grdBoostClsModel.estimators_:    
    count = count + 1
    estPred = estimator[0].predict(testData.to_numpy())    
    print('{} Model {} Strength = {}'.format(estimator, count,estPred[0]))
printLine()

print('Query Test Data :->')
print(testData)
heartIssue = grdBoostClsModel.predict(testData)
print('Final Prediction Heart Issue = {}'.format(heartIssue[0]))
printLine()