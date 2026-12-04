from pandas import read_csv, concat, DataFrame
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from pickle import dump

def printLine():
    print('---------------------------------------------------------------------------------------------------------------------------')

titanicDf = read_csv('train.csv')
colNames = titanicDf.columns.tolist()
print('Column Names = {0}'.format(colNames))
printLine()

titanicDf.drop(columns=['PassengerId','Name','Ticket','Cabin'], inplace=True)#Remove un-relevant columns
print(titanicDf.sample(10))
printLine()

#To get null values count 
nullInfoDf = titanicDf.isnull().sum().reset_index()
print("Missing Value Count =>")
print(nullInfoDf)
printLine()

#Here column Age & Embarked has null values
simImpAgeObj = SimpleImputer(strategy='mean')
titanicDf['Age'] = simImpAgeObj.fit_transform(titanicDf[['Age']])

simImpEmbarkedObj = SimpleImputer(strategy='most_frequent')
titanicDf[['Embarked']] = simImpEmbarkedObj.fit_transform(titanicDf[['Embarked']])

#To get null values count 
nullInfoDf = titanicDf.isnull().sum().reset_index()
print("Missing Value Count =>")
print(nullInfoDf)
printLine()

#For columns 'Sex' & 'Embarked'. It is Nominal Categorical data apply OneHotEncoder() 
oheObj = OneHotEncoder(sparse_output=False)
oheDataArray = oheObj.fit_transform(titanicDf[['Sex','Embarked']])
oheDf = DataFrame(data = oheDataArray, columns=oheObj.get_feature_names_out())
titanicDf = concat(objs=[titanicDf, oheDf], axis=1)
print(titanicDf)
printLine()

#Here You will have full data with encoded & without encoded
print(titanicDf.sample(10))
colNames = titanicDf.columns.tolist()
print(colNames)
printLine()
titanicDf.drop(columns=['Sex','Embarked'],inplace=True)#To remove categorical data as we have encoded values now
print(titanicDf)
printLine()

X = titanicDf.drop(columns=['Survived']) 
Y = titanicDf['Survived']

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2)

#Here create DecisionTreeClassifier() model 
desTreeCalObj = DecisionTreeClassifier()
desTreeCalObj.fit(X_train, Y_train)
y_pred = desTreeCalObj.predict(X_test)
score = desTreeCalObj.score(X_test, Y_test)
print('Model Score = {0}'.format(score*100))

#The pickle.dump() method in Python is used for serialization, 
#also known as pickling, of Python objects into a byte stream and writing that stream to a file.
dump(obj=oheObj, file=open('models/oheObj.pkl','wb'))
dump(obj=desTreeCalObj, file=open('models/desTreeCalObj.pkl','wb'))