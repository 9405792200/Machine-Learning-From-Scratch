from pandas import read_csv
from sklearn.model_selection import train_test_split
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import accuracy_score

def printLine():
    print('-------------------------------------------------------------------------------------------------------------------------------')

heartDf = read_csv('heart.csv')
shapeDf = heartDf.shape
print('Shape of DataFrame = {}'.format(shapeDf))
printLine()
print('Sample DataFrame :->')
print(heartDf.sample(10))
printLine()

YcolName = 'target'
XcolName = heartDf.columns.tolist()
XcolName.remove(YcolName)
print('XcolName = {}'.format(XcolName))
print('YcolName = {}'.format(YcolName))
printLine()

X_train, X_test, Y_train, Y_test = train_test_split(heartDf[XcolName], heartDf[YcolName], test_size=0.3, random_state=0)
#An AdaBoost classifier is a meta-estimator that begins by fitting a classifier on the original dataset and then 
#fits additional copies of the classifier on the same dataset but where the weights of incorrectly classified instances are adjusted 
#such that subsequent classifiers focus more on difficult cases.
adaBoostClsModel = AdaBoostClassifier(estimator=None, n_estimators=10) #If None, then the base estimator is DecisionTreeClassifier initialized with max_depth=1.
adaBoostClsModel.fit(X_train, Y_train)
y_prediction = adaBoostClsModel.predict(X_test)
print('Classes in DataFrame = {}'.format(adaBoostClsModel.classes_))
print('Base estimator = {}'.format(adaBoostClsModel.estimator_))
print('Collection of sub-estimators = {}'.format(adaBoostClsModel.estimators_))
print('weight of each estimator = {}'.format(adaBoostClsModel.estimator_weights_.tolist())) #Weights for each estimator in the boosted ensemble
print('error of each estimator = {}'.format(adaBoostClsModel.estimator_errors_.tolist())) #Classification error for each estimator in the boosted ensemble.
fetNameImp = dict(zip(adaBoostClsModel.feature_names_in_.tolist(), adaBoostClsModel.feature_importances_.tolist()))
print(fetNameImp)
printLine()

#chek Model performance 
count = 0
for eachEstimator in adaBoostClsModel.estimators_:
    count = count + 1
    model_predd = eachEstimator.predict(X_test.to_numpy())
    score = accuracy_score(y_true=Y_test, y_pred=model_predd)
    print('Model={} Count={} Score={}'.format(eachEstimator, count, score))
printLine()
score = accuracy_score(y_true=Y_test, y_pred=y_prediction)
print('AdaBoostClassifier() Final Model Score = {}'.format(score))
printLine()