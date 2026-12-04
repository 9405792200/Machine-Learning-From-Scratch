from pandas import read_csv, DataFrame
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler 
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

def printLine():
    print('--------------------------------------------------------------------------------------------------------------')

heartDf = read_csv('heart.csv')
shapeDf = heartDf.shape
dupCount = heartDf.duplicated().sum()
print('Shape of DataFrame = {}'.format(shapeDf))
print('Duplicate Count = {}'.format(dupCount))
printLine()
print('Sample Data :->')
print(heartDf.sample(10))
printLine()

YColName = 'target'
XColName = heartDf.columns.tolist()
XColName.remove(YColName)
print('XColName = {}'.format(XColName))
print('YColName = {}'.format(YColName))
printLine()

stdSclObj = StandardScaler()
heartDf[XColName] = stdSclObj.fit_transform(heartDf[XColName])
print('Sample Data After Scale:->')
print(heartDf.sample(10))
printLine()

X_train, X_test, Y_train, Y_test = train_test_split(heartDf[XColName], heartDf[YColName], test_size=0.3, random_state=0)
#---------------- Model code ---------------------------------------------
knnClsModel = KNeighborsClassifier(n_neighbors=3)  #Classifier implementing the k-nearest neighbors vote.
knnClsModel.fit(X_train, Y_train)
y_pred = knnClsModel.predict(X_test)
print('Classes in DataFrame = {}'.format(knnClsModel.classes_))
print('Feature Names In = {}'.format(knnClsModel.feature_names_in_.tolist()))
print('Effective Metrics = {}'.format(knnClsModel.effective_metric_))
print('Effective Metric Params = {}'.format(knnClsModel.effective_metric_params_))
print('outputs_2d_ = {}'.format(knnClsModel.outputs_2d_))
printLine()
#-------------------- Model performance ---------------------------------------
modelScore = accuracy_score(y_true=Y_test, y_pred=y_pred)
print('KNeighborsClassifier() Model Score = {}'.format(modelScore))
printLine()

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

print('Query Test Data :->')
print(testData)
printLine()

testData[testData.columns] = stdSclObj.transform(testData)
print('Query Test Data After Scale :->')
print(testData)
printLine()

stcPred = knnClsModel.predict(testData)
print('Final KNeighborsClassifier() Model Prediction = {}'.format(stcPred[0]))
printLine()