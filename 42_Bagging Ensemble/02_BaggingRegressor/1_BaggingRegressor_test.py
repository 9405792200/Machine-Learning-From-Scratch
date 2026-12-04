from pandas import read_csv, DataFrame
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import BaggingRegressor
from sklearn.metrics import r2_score

def printLine():
    print('------------------------------------------------------------------------------------------------------------------------------')
    
concreteDf = read_csv('concrete_data.csv')
shape = concreteDf.shape
print('Shape of DataFrame = {}'.format(shape))
printLine()
print('Sample DataFrame Data :->')
print(concreteDf.sample(10))
printLine()

yColName = 'Strength'
xColName = concreteDf.columns.tolist()
xColName.remove(yColName)

print('XColName = {}'.format(xColName))
print('YColName = {}'.format(yColName))
printLine()

X_train, X_test, Y_train, Y_test = train_test_split(concreteDf[xColName], concreteDf[yColName], test_size=0.3, random_state=0)
trainShape = X_train.shape
print('Shape of Training Data = {}'.format(trainShape))
printLine()

#---------------------- BaggingRegressor() Model ---------------------------------
baggRegModel = BaggingRegressor(estimator=DecisionTreeRegressor(), n_estimators=11, max_samples=0.4, bootstrap=True)
baggRegModel.fit(X_train, Y_train)
print('Model Feature Names In = {}'.format(baggRegModel.feature_names_in_.tolist()))
print('Base Estimator Used = {}'.format(baggRegModel.estimator_)) #The base estimator from which the ensemble is grown
print('Collection of Sub estimators = {}'.format(baggRegModel.estimators_))#The collection of fitted sub-estimators.
print('Estimator Samples Shape = {}'.format(baggRegModel.estimators_samples_[0].shape))
print('n features in = {}'.format(baggRegModel.n_features_in_))
printLine()

#------------------------ Sub estimator model score ------------------
count = 0
for estimator in baggRegModel.estimators_:
    count = count + 1
    estPred = estimator.predict(X_test.to_numpy())
    r2score = r2_score(y_true=Y_test, y_pred=estPred)
    print('{} Model {} Score = {}'.format(estimator, count,r2score))
printLine()
#-------------------------- Model Performance -------------------------
y_prediction = baggRegModel.predict(X_test)
r2Score = r2_score(y_true=Y_test, y_pred=y_prediction)
print('BaggingRegressor() Final Model Score = {}'.format(r2Score))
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
for estimator in baggRegModel.estimators_:
    count = count + 1
    estPred = estimator.predict(testDf.to_numpy())    
    print('{} Model {} Strength = {}'.format(estimator, count,estPred[0]))
printLine()

strengthPred = baggRegModel.predict(testDf)
print('Final Model Strength = {}'.format(strengthPred[0]))
printLine()
          