from pandas import read_csv
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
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

#Here need to do outside of ColumnTransformer() because if we do inside it will add one more dynamic variable  
simEmb = SimpleImputer(strategy='most_frequent')
titanicDf[['Embarked']] = simEmb.fit_transform(titanicDf[['Embarked']])

X = titanicDf.drop(columns=['Survived'])
Y = titanicDf['Survived']

X_train, X_test, Y_train, Y_test = train_test_split(X,Y,test_size=0.2)

#Here ColumnTransformer for Age,Sex,Embarked  
ctAgeSexEmbark = ColumnTransformer(
    transformers=[
        ('simAge', SimpleImputer(strategy='mean'), ['Age']),       
        ('ohe', OneHotEncoder(sparse_output=False), ['Sex','Embarked'])
    ],
    remainder='passthrough'
)

model = DecisionTreeClassifier()

#Pipeline object allows for chaining multiple estimators together.  
pipelineObj = Pipeline(steps=[
    ('ctAgeSexEmbark',ctAgeSexEmbark),
    ('model',model)
])

pipelineObj.fit(X_train, Y_train)
trainScore = pipelineObj.score(X_train, Y_train)
testScore = pipelineObj.score(X_test, Y_test)

print('Train Score = {0}'.format(trainScore * 100 ))
print('Test Score = {0}'.format(testScore * 100 ))
printLine()
#The named_steps attribute of a Pipeline object is a dictionary that stores the individual steps 
#(transformers or estimators) within the pipeline, using their assigned names as keys.
print(pipelineObj.named_steps) #To ge
printLine()

dump(obj = pipelineObj , file=open('model/pipelinObj.pkl','wb'))