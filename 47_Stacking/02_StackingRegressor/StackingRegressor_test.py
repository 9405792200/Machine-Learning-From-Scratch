from pandas import read_csv, DataFrame
from sklearn.model_selection import train_test_split
from sklearn.ensemble import StackingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error,root_mean_squared_error, mean_absolute_error

def printLine():
    print('------------------------------------------------------------------------------------------------')

concreteDf = read_csv('concrete_data.csv')
dupCount = concreteDf.duplicated().sum()
print('Duplicate Record In DataFrame = {}'.format(dupCount))

concreteDf = concreteDf.drop_duplicates()
dupCount = concreteDf.duplicated().sum()
print('Duplicate Record In DataFrame After Remove = {}'.format(dupCount))

shapeDf = concreteDf.shape
print('Shape of DataFrame = {}'.format(shapeDf))
printLine()

yColName = 'Strength'
xColName = concreteDf.columns.tolist()
xColName.remove(yColName)

print('XColName = {}'.format(xColName))
print('YColName = {}'.format(yColName))
printLine()

X_train, X_test, Y_train, Y_test = train_test_split(concreteDf[xColName], concreteDf[yColName], test_size=0.3, random_state=0)

baseEstimator = [('lr', LinearRegression()),('dtr', DecisionTreeRegressor()),('gbr', GradientBoostingRegressor())]
#Stack of estimators with a final regressor.
#Stacked generalization consists in stacking the output of individual estimator and use a regressor to compute the final prediction. 
#Stacking allows to use the strength of each individual estimator by using their output as input of a final estimator.
stcRegModel = StackingRegressor(estimators=baseEstimator, final_estimator=RandomForestRegressor(), cv=10)
stcRegModel.fit(X_train, Y_train)
y_pred = stcRegModel.predict(X_test)

print('Input Feature Names = {}'.format(stcRegModel.feature_names_in_.tolist()))
print('Base Estimators = {}'.format(stcRegModel.estimators_))
print('Final Estimators = {}'.format(stcRegModel.final_estimator_))
print('Named Estimators = {}'.format(stcRegModel.named_estimators_))
printLine()
#-------------------------------------- model performance ---------------------------------------------------------------------------------
for baseEstimator in stcRegModel.estimators_:
    baseEstPred = baseEstimator.predict(X_test)
    r2Score = r2_score(y_true=Y_test, y_pred=baseEstPred)
    mse = mean_squared_error(y_true=Y_test, y_pred=baseEstPred)
    rmse = root_mean_squared_error(y_true=Y_test, y_pred=baseEstPred)
    mae = mean_absolute_error(y_true=Y_test, y_pred=baseEstPred)
    print('{} Model r2_score = {}'.format(baseEstimator, r2Score))
    print('{} Model MSE = {} unit^2'.format(baseEstimator, mse))
    print('{} Model RMSE = {}'.format(baseEstimator, rmse))
    print('{} Model MAE = {}'.format(baseEstimator, mae))
    printLine()
    
r2Score = r2_score(y_true=Y_test, y_pred=y_pred)
mse = mean_squared_error(y_true=Y_test, y_pred=y_pred)
rmse = root_mean_squared_error(y_true=Y_test, y_pred=y_pred)
mae = mean_absolute_error(y_true=Y_test, y_pred=y_pred)
print('StackingRegressor() Model r2_score = {}'.format(r2Score))
print('StackingRegressor() Model MSE = {} unit^2'.format(mse))
print('StackingRegressor() Model RMSE = {}'.format(rmse))
print('StackingRegressor() Model MAE = {}'.format(mae))
printLine()

#----------------------- Query Point ------------------------------------
Cement = 362.6
Blast_Furnace_Slag = 189 
Fly_Ash = 0
Water = 164.9	
Superplasticizer = 11.6	
Coarse_Aggregate = 944.7		
Fine_Aggregate	= 755.8
Age = 91

testDf = DataFrame( data=[[Cement, Blast_Furnace_Slag, Fly_Ash, Water, Superplasticizer, Coarse_Aggregate, Fine_Aggregate, Age]], 
                    columns=['Cement','Blast Furnace Slag','Fly Ash','Water','Superplasticizer','Coarse Aggregate','Fine Aggregate','Age']
                  )
print('Test Data Query point :->')                  
print(testDf)
printLine()

for baseEst in stcRegModel.estimators_:
    basePred = baseEst.predict(testDf)
    print('{} Model Prediction = {}'.format(baseEst, basePred[0]))
printLine()

strengthPred = stcRegModel.predict(testDf)
print('Final Model Strength = {}'.format(strengthPred[0]))
printLine()

