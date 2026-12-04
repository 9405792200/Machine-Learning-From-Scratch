from pickle import load
from pandas import DataFrame

object = load(open(r'model/pipelinObj.pkl','rb'))

#Sample Input 
pClass = 1
sex = 'female'  
Age = 50
SibSp = 0
Parch = 0
Fare = 31
Embarked = 'S'

sampleInputDf = DataFrame(data=[[pClass, sex, Age, SibSp, Parch, Fare, Embarked]], columns=object.feature_names_in_)
prediction = object.predict(sampleInputDf)

print('Pasenger Detail :-> ')
print(sampleInputDf)
result = None
if prediction == 0:
    result = 'Not Survived'
else:
    result = 'Survived'
print('Result = {0}'.format(result))
