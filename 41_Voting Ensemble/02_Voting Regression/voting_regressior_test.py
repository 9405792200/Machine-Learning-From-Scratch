from pandas import read_csv, DataFrame
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import VotingRegressor
from sklearn.metrics import r2_score

def printLine():
    print('------------------------------------------------------------------------------------------------------------------------------------')

concrereDf = read_csv('concrete_data.csv')
shape = concrereDf.shape
print('Shape of DataFrame = {}'.format(shape))
printLine()
print('Sample Data is :->')
print(concrereDf.sample(10))
printLine()
nullDf = concrereDf.isnull().sum().reset_index()
nullDf.columns = ['Col_Name','Count']
print('Null DataFrame Information :->')
print(nullDf)
printLine()

yColName = 'Strength'
xColName = concrereDf.columns.tolist()
xColName.remove(yColName)

print('XColName = {}'.format(xColName))
print('YColName = {}'.format(yColName))
printLine()

X_train, X_test, Y_train, Y_test = train_test_split(concrereDf[xColName], concrereDf[yColName], test_size=0.3, random_state=0)

estimator = [('lr',LinearRegression()),('dtr',DecisionTreeRegressor()),('knr',KNeighborsRegressor())]

#Prediction voting regressor for unfitted estimators
#"A voting regressor is an ensemble meta-estimator that fits several base regressors, each on the whole dataset. 
#Then it averages the individual predictions to form a final prediction."
votRegModel = VotingRegressor(estimators=estimator)
votRegModel.fit(X_train, Y_train)
print('Feature names in for model = {}'.format(votRegModel.feature_names_in_.tolist()))
print('Sub estimator used in VotingRegressor = {}'.format(votRegModel.estimators_))
print('Named estimator used in VotingRegressor = {}'.format(votRegModel.named_estimators_))
printLine()

#--------------- Performace Matrics -------------------------------------
for estimator in votRegModel.estimators_:
    subEstPred = estimator.predict(X_test)
    score = r2_score(y_true=Y_test, y_pred=subEstPred)
    print('{} Model r2 Score = {}'.format(estimator,score))
    
y_prediction = votRegModel.predict(X_test)
modelScore = r2_score(y_true=Y_test, y_pred=y_prediction)
print('VotingRegressor() Model final r2 Score = {}'.format(modelScore))
printLine()

#------------------ Query Point -----------------------------------------
cement = 237.5  
Blast_Furnace_Slag = 237.5
Fly_Ash	= 0
Water = 228
Superplasticizer = 0	
Coarse_Aggregate = 932
Fine_Aggregate = 594	
Age = 270

testDf = DataFrame(data=[[cement, Blast_Furnace_Slag, Fly_Ash, Water, Superplasticizer, Coarse_Aggregate, Fine_Aggregate, Age]], 
                   columns=['Cement','Blast Furnace Slag','Fly Ash','Water','Superplasticizer','Coarse Aggregate','Fine Aggregate','Age'])

print('Query Point --->')
print(testDf)
print('Prediction For Query point :->')

for estimator in votRegModel.estimators_:
    e_strength = estimator.predict(testDf)
    print('{} Strength Prediction = {}'.format(estimator,e_strength[0]))

p_Strength = votRegModel.predict(testDf)
print('VotingRegressor() Strength Final Prediction = {}'.format(p_Strength[0]))
printLine()