from pandas import read_csv
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, MaxAbsScaler, MinMaxScaler, PowerTransformer, RobustScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

def printLine():
    print('-------------------------------------------------------------------------------------')

trainDf = read_csv('train.csv')
trainDf.drop(columns=['PassengerId','Name','Ticket','Cabin'], inplace=True)
print(trainDf.sample(10))
printLine()

nullDf = trainDf.isnull().sum().reset_index()
nullDf.columns = ['Col Name','Count']
print(nullDf)
printLine()

numericalColName = trainDf.select_dtypes(include='number').columns.tolist()
numericalColName.remove('Survived')
categoricalColName = trainDf.select_dtypes(include='object').columns.tolist()
print('Numerical col = {0}'.format(numericalColName))
print('Categorical col = {0}'.format(categoricalColName))
printLine()

X = trainDf.drop(columns='Survived')
Y = trainDf['Survived']

#Create pipeline for Numerical columns 
numericalPipeline = Pipeline(steps=[
        ('num_imputer',SimpleImputer(strategy='mean')),
        ('num_scale', RobustScaler()),
    ]
)

#Create pipeline for Categorical columns
categoricalPipeline = Pipeline(steps=[
        ('cat_imputer',SimpleImputer(strategy='most_frequent')),
        ('cat_ohe', OneHotEncoder(sparse_output=False, drop='first'))
    ]
)

#Create column trasformer for numerical & categorical data  
preProcessing = ColumnTransformer([
    ('num',numericalPipeline, numericalColName),
    ('cat', categoricalPipeline, categoricalColName),    
],
remainder='drop')

#Create pipeline for data preProcessing & for model
pipelineObj = Pipeline(steps=[
        ('datapre', preProcessing),
        ('model', LogisticRegression(C=0.1, solver='liblinear'))
    ]
)


X_train, X_test, Y_train, Y_test = train_test_split(X,Y, test_size=0.2, random_state=42)
pipelineObj.fit(X_train, Y_train) #fit data with X_train & Y_train

print('Feature Name In = {0}'.format(preProcessing.feature_names_in_))
print('Feature Name Out = {0}'.format(preProcessing.get_feature_names_out().tolist()))
printLine()
print('Test Score = {0}'.format(pipelineObj.score(X_test, Y_test)*100))
print('Train Score = {0}'.format(pipelineObj.score(X_train, Y_train)*100))
printLine()

#param_grid for GridSearchCV() for parameter tuning 
param_grid = {
    'datapre__num__num_imputer__strategy':['mean', 'median', 'constant','most_frequent'], #Dictionary key name is important in it. it should be in sequnce bottom-top 
    'datapre__num__num_scale':[MinMaxScaler(), MaxAbsScaler(), RobustScaler(),PowerTransformer()],#Dictionary key name is important in it. it should be in sequnce bottom-top
    'datapre__cat__cat_imputer__strategy' : ['constant', 'most_frequent'] , #Dictionary key name is important in it . it should be in sequnce bottom-top
    'model__C' : [0.1, 1, 10], #Dictionary key name is important in it. it should be in sequence bottom-top 
    'model__solver': ['lbfgs','liblinear'] #Dictionary key name is important in it. it should be in sequence bottom-top 
}

print('Please wait GridSearchCV Is in progress....')
gridSearchCVObj = GridSearchCV(pipelineObj, param_grid, cv = 10)
gridSearchCVObj.fit(X_train, Y_train)
print('Best Params = {0}'.format(gridSearchCVObj.best_params_))
printLine()
print('Best Estimator = {0}'.format(gridSearchCVObj.best_estimator_))
printLine()
