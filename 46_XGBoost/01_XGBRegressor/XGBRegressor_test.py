from pandas import read_csv, DataFrame
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
from sklearn.metrics import r2_score, root_mean_squared_error, mean_absolute_error, mean_squared_error

def printLine():
    print('---------------------------------------------------------------------------------------------------------------------------------')

concreteDf = read_csv('concrete_data.csv')
print('Sample Data :->')
print(concreteDf.sample(10))
printLine()

yColName = 'Strength'
xColName = concreteDf.columns.tolist()
xColName.remove(yColName)

print('XColName = {}'.format(xColName))
print('YColName = {}'.format(yColName))
printLine()

X_train, X_test, Y_train, Y_test = train_test_split(concreteDf[xColName], concreteDf[yColName], test_size=0.3, random_state=0)

#Scikit-Learn Wrapper interface for XGBoost.
xgbRegModel = XGBRegressor(n_estimators=100, max_depth=8)
xgbRegModel.fit(X_train, Y_train)
y_pred = xgbRegModel.predict(X_test)

impFeat = dict(zip(xgbRegModel.feature_names_in_.tolist(),xgbRegModel.feature_importances_.tolist()))
print('Feature importance :->')
print(impFeat)
print('Intercept = {}'.format(xgbRegModel.intercept_))
print('n_estimators = {}'.format(xgbRegModel.n_estimators))
print('reg_alpha = {}'.format(xgbRegModel.reg_alpha))
printLine()

r2Score = r2_score(y_true=Y_test, y_pred=y_pred)
rmse = root_mean_squared_error(y_true=Y_test, y_pred=y_pred)
mae = mean_absolute_error(y_true=Y_test, y_pred=y_pred)
mse = mean_squared_error(y_true=Y_test, y_pred=y_pred)
print('Model XGBRegressor() r2_Score = {}'.format(r2Score))
print('Model XGBRegressor() rmse = {}'.format(rmse))
print('Model XGBRegressor() mae = {}'.format(mae))
print('Model XGBRegressor() mse = {}'.format(mse))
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

strengthPred = xgbRegModel.predict(testDf)
print('Final Model Strength = {}'.format(strengthPred[0]))
printLine()
