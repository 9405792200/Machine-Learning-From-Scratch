from pickle import load
from numpy import array, concatenate
from pandas import DataFrame

#The pickle.load() method in Python is used to deserialize or "unpickle" a Python object from a binary file. 
#This means it takes a stream of bytes that represents a previously pickled Python object and reconstructs it back into its original form in memory
desTreeClaObj = load(open(r'models\desTreeCalObj.pkl','rb'))
oheObj = load(open(r'models\oheObj.pkl','rb'))

#The getattr() function in Python is a built-in function used to retrieve the value of a named attribute from an object. 
#Its syntax is getattr(object, name[, default]).
inputFeatureName = getattr(desTreeClaObj, 'feature_names_in_')
print('Train Feature Name Order = {0}'.format(inputFeatureName.tolist()))
print('-'*130)
inputFeatureNameOhe = getattr(oheObj, 'feature_names_in_')
print('OneHotEncoder Order = {0}'.format(inputFeatureNameOhe.tolist()))
print('-'*130)
#Sample Input 
pClass = 1
sex = 'male'  
Age = 50
SibSp = 0
Parch = 0
Fare = 310
Embarked = 'S' 

sexEnbDic = {'Sex': sex, 'Embarked': Embarked}
sexEnbDf = DataFrame(data=sexEnbDic, index=[0])

sexEncVal = oheObj.transform(sexEnbDf[['Sex', 'Embarked']]) #To convert Sex & Embarked into Dummy Variable using OneHotEncoder() 

testInput=array([pClass, Age, SibSp, Parch, Fare])
testInputFull = concatenate((testInput, sexEncVal.flatten()),axis=0) #To combine all independent variable in 1-D array
testInputFullDf = DataFrame(data=[testInputFull], columns = inputFeatureName) #conver 1-D array in to DataFrame 

prediction = desTreeClaObj.predict(testInputFullDf) #Call predict() method on model

print('Pasenger Detail :-> ')
print(testInputFullDf)
result = None
if prediction == 0:
    result = 'Not Survived'
else:
    result = 'Survived'
print('Result = {0}'.format(result))
