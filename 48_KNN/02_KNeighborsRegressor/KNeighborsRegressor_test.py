from pandas import read_csv, DataFrame
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import r2_score 
from sklearn.preprocessing import StandardScaler

def printLine():
    print('-------------------------------------------------------------------------------------------------------------------------------------------------')

concrDf = read_csv('concrete_data.csv')
shapeDf = concrDf.shape
print('Shape of DataFrame = {}'.format(shapeDf))
printLine()
print('Sample of DataFrame :->')
print(concrDf.sample(10))
printLine()

yColName = 'Strength'
xColName = concrDf.columns.tolist()
xColName.remove(yColName)
print('XColName = {}'.format(xColName))
print('YColName = {}'.format(yColName))
printLine()

stdSclObj = StandardScaler()
concrDf[xColName] = stdSclObj.fit_transform(concrDf[xColName])
print('Sample of DataFrame After Scale :->')
print(concrDf.sample(10))
printLine()

X_train, X_test, Y_train, Y_test = train_test_split(concrDf[xColName], concrDf[yColName], test_size=0.3, random_state=0)

knnRegModel = KNeighborsRegressor(n_neighbors=3) #Regression based on k-nearest neighbors.
knnRegModel.fit(X_train, Y_train)
y_prediction = knnRegModel.predict(X_test)

#-------------------- Model performance ---------------------------------------
r2Score = r2_score(y_true=Y_test, y_pred=y_prediction)
print('Model KNeighborsRegressor() r2_Score {}'.format(r2Score))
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

testDf[testDf.columns] = stdSclObj.transform(testDf)
print('Test Data Query point After Scale :->')                  
print(testDf)
printLine()

strengthPred = knnRegModel.predict(testDf)
print('Final Model Strength = {}'.format(strengthPred[0]))
printLine()