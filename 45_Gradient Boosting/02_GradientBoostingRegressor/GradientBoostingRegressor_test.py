from pandas import read_csv, DataFrame
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error, root_mean_squared_error

def printLine():
    print('------------------------------------------------------------------------------------------------------------------------')

concreteDf = read_csv('concrete_data.csv')
shapeDf = concreteDf.shape
print('Shape of DataFrame = {}'.format(shapeDf))
printLine()

print('Sample Data :->')
print(concreteDf.sample(10))
printLine()

yColName = 'Strength'
xColName = concreteDf.columns.tolist()
xColName.remove(yColName)
print('XColName = {}'.format(xColName))
print('YColName = {}'.format(yColName))
printLine()

X_train, X_test, Y_train, Y_test = train_test_split(concreteDf[xColName], concreteDf[yColName], test_size=0.3, random_state=1)

#--------------------- GradientBoostingRegressor() Model ---------------------------------
#Gradient Boosting for regression.
#This estimator builds an additive model in a forward stage-wise fashion; it allows for the optimization of arbitrary differentiable loss functions. 
#In each stage a regression tree is fit on the negative gradient of the given loss function.
grdBstRegModel = GradientBoostingRegressor(loss='absolute_error', n_estimators=10, learning_rate=1, max_depth=6)
grdBstRegModel.fit(X_train, Y_train)
print('Feature Names In = {}'.format(grdBstRegModel.feature_names_in_.tolist()))
print('Feature import = {}'.format(grdBstRegModel.feature_importances_.tolist()))
print('Estimators = {}'.format(grdBstRegModel.estimators_.tolist()))
print('Tha Loss Of Model = {}'.format(grdBstRegModel.train_score_.tolist()))#The i-th score train_score_[i] is the loss of the model at iteration i on the in-bag sample. 
print('n_estimators = {}'.format(grdBstRegModel.n_estimators_))
printLine()

y_pred = grdBstRegModel.predict(X_test)
r2Score = r2_score(y_true=Y_test, y_pred = y_pred)
meanSqrError = mean_squared_error(y_true=Y_test, y_pred = y_pred)
meanAbsError = mean_absolute_error(y_true=Y_test, y_pred = y_pred)
rmse = root_mean_squared_error(y_true=Y_test, y_pred = y_pred)
print('GradientBoostingRegressor() Model r2 Score = {}'.format(r2Score))
print('GradientBoostingRegressor() Model MSE = {} Unit^2'.format(meanSqrError))
print('GradientBoostingRegressor() Model MAE = {} Unit'.format(meanAbsError))
print('GradientBoostingRegressor(0 Model RMSE = {} Unit'.format(rmse))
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
for estimator in grdBstRegModel.estimators_:    
    count = count + 1
    estPred = estimator[0].predict(testDf.to_numpy())    
    print('{} Model {} Strength = {}'.format(estimator, count,estPred[0]))
printLine()

strengthPred = grdBstRegModel.predict(testDf)
print('Final Model Strength = {}'.format(strengthPred[0]))
printLine()