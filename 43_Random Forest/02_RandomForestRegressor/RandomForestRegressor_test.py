from pandas import read_csv, DataFrame
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

def printLine():
    print('-------------------------------------------------------------------------------------------------------------------------------')

concreateDf = read_csv('concrete_data.csv')
shape = concreateDf.shape
print('Concreate Shape DataFrame = {}'.format(concreateDf.shape))
printLine()
print('Sample Data :->')
print(concreateDf.sample(10))
printLine()

yColName = 'Strength'
xColName = concreateDf.columns.tolist()
xColName.remove(yColName)
print('XColName = {}'.format(xColName))
print('YColName = {}'.format(yColName))
printLine()

X_train, X_test, Y_train, Y_test = train_test_split(concreateDf[xColName], concreateDf[yColName], test_size=0.3, random_state=0)
trainingShape = X_train.shape
print('Training Shape = {}'.format(trainingShape))
printLine()

#--------------- RandomForestRegressor() Model -------------------------
ranForRegModel = RandomForestRegressor(n_estimators=10, criterion= 'squared_error')
ranForRegModel.fit(X_train, Y_train)
print('Estimator = {}'.format(ranForRegModel.estimator_))
print('Estimators = {}'.format(ranForRegModel.estimators_))#The collection of fitted sub-estimators.
print('Estimator sample shape = {}'.format(ranForRegModel.estimators_samples_[0].shape))
featImpDict = dict(zip(ranForRegModel.feature_names_in_.tolist(), ranForRegModel.feature_importances_.tolist()))
print(featImpDict)
printLine()
#----------------- Model Performance ------------------------------
y_pred = ranForRegModel.predict(X_test) 
r2Score = r2_score(y_true=Y_test, y_pred=y_pred)
print('RandomForestRegressor() Final Model Score = {}'.format(r2Score))
printLine()

#---------------- sub estimator model score -------------------------
count = 0
for estimator in ranForRegModel.estimators_:
    count = count + 1
    estPred = estimator.predict(X_test.to_numpy())
    r2Score = r2_score(y_true=Y_test, y_pred=estPred)
    print('{} Model Score = {} Count = {}'.format(estimator, r2Score, count))
printLine()

#----------------------- Query Point ------------------------------------
Cement = 250.2	
Blast_Furnace_Slag = 166.8 
Fly_Ash = 0
Water = 203.5	
Superplasticizer = 0	
Coarse_Aggregate = 977.6		
Fine_Aggregate	= 694.1	
Age = 90

testDf = DataFrame( data=[[Cement, Blast_Furnace_Slag, Fly_Ash, Water, Superplasticizer, Coarse_Aggregate, Fine_Aggregate, Age]], 
                    columns=['Cement','Blast Furnace Slag','Fly Ash','Water','Superplasticizer','Coarse Aggregate','Fine Aggregate','Age']
                  )
print('Test Data Query point :->')                  
print(testDf)

print('Collection of Estimators Prediciton :->')
count = 0
for estimator in ranForRegModel.estimators_:
    count = count + 1
    estPred = estimator.predict(testDf.to_numpy())    
    print('{} Model {} Strength = {}'.format(estimator, count,estPred[0]))
printLine()

strengthPred = ranForRegModel.predict(testDf)
print('Final Model Strength = {}'.format(strengthPred[0]))
printLine()