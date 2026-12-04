from pandas import read_csv
from sklearn.model_selection import train_test_split
from sklearn.ensemble import AdaBoostRegressor
from sklearn.metrics import r2_score

def printLine():
    print('-----------------------------------------------------------------------------------------------------------------------------')

concreateDf = read_csv('concrete_data.csv')
shapeDf = concreateDf.shape
print('Shape of DataFrame = {}'.format(shapeDf))
printLine()

print('Sample Data:->')
print(concreateDf.sample(10))
printLine()

YcolName = 'Strength'
XcolName = concreateDf.columns.tolist()
XcolName.remove(YcolName)

print('XcolName = {}'.format(XcolName))
print('YcolName = {}'.format(YcolName))
printLine()

X_train, X_test, Y_train, Y_test = train_test_split(concreateDf[XcolName], concreateDf[YcolName], test_size=0.3, random_state=0)

#An AdaBoost regressor is a meta-estimator that begins by fitting a regressor on the original dataset 
#and then fits additional copies of the regressor on the same dataset but where the weights of instances are adjusted according to the error of the 
#current prediction. As such, subsequent regressors focus more on difficult cases.
adaBoostRegModel = AdaBoostRegressor(n_estimators=10, loss='square') #If None, then the base estimator is DecisionTreeRegressor initialized with max_depth=3.
adaBoostRegModel.fit(X_train, Y_train)
y_prediction = adaBoostRegModel.predict(X_test)
print('Base estimator = {}'.format(adaBoostRegModel.estimator_))
print('Collection of sub-estimators = {}'.format(adaBoostRegModel.estimators_))
print('weight of each estimator = {}'.format(adaBoostRegModel.estimator_weights_.tolist())) #Weights for each estimator in the boosted ensemble
print('error of each estimator = {}'.format(adaBoostRegModel.estimator_errors_.tolist())) #Classification error for each estimator in the boosted ensemble.
fetNameImp = dict(zip(adaBoostRegModel.feature_names_in_.tolist(), adaBoostRegModel.feature_importances_.tolist()))
print(fetNameImp)
printLine()
#--------------------- Model performance ---------------------------------
count = 0
for eachEstimator in adaBoostRegModel.estimators_:
    count = count + 1
    model_predd = eachEstimator.predict(X_test.to_numpy())
    score = r2_score(y_true=Y_test, y_pred=model_predd)
    print('Model={} Count={} Score={}'.format(eachEstimator, count, score))
printLine()

r2Score = r2_score(y_true=Y_test, y_pred=y_prediction)
print('AdaBoostRegressor() final Model r2 Score = {}'.format(r2Score))
printLine()