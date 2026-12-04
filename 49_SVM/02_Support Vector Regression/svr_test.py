from pandas import read_csv, DataFrame
from sklearn.model_selection import train_test_split
from sklearn.svm import SVR
from sklearn.metrics import r2_score

def printLine():
    print('---------------------------------------------------------------------------------------------------------------------------')

concreteDf = read_csv('concrete_data.csv')
shapeDf = concreteDf.shape
dupRecCount = concreteDf.duplicated().sum()
print('Duplicate Record Count = {} '.format(dupRecCount))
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

X_train, X_test, Y_train, Y_test = train_test_split(concreteDf[xColName], concreteDf[yColName], test_size=0.3)
#---------------------------- model train -----------------------------
svrModel = SVR(kernel='linear')
svrModel.fit(X_train, Y_train)
y_predction = svrModel.predict(X_test)
print('Feature Name In = {}'.format(svrModel.feature_names_in_.tolist()))
print('Feature Weigth = {}'.format(svrModel.coef_.tolist()))
print('Intercept = {}'.format(svrModel.intercept_))
print('Fit status = {}'.format(svrModel.fit_status_))
#---------------- Model performance -----------------------------------
r2score = r2_score(y_true=Y_test, y_pred=y_predction)
print('Model SVR() Score = {}'.format(r2score))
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

strengthPred = svrModel.predict(testDf)
print('Final Model Strength = {}'.format(strengthPred[0]))
printLine()