from pandas import read_csv, DataFrame
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder, OrdinalEncoder, MinMaxScaler,RobustScaler, MaxAbsScaler, PowerTransformer 
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split,GridSearchCV

def printLine():
    print('---------------------------------------------------------------------------------')

covidDf = read_csv('covid_toy.csv')
lblEncObj = LabelEncoder()
covidDf['has_covid'] = lblEncObj.fit_transform(covidDf['has_covid'])
print(covidDf.sample(10))
printLine()

nullDf = covidDf.isnull().sum().reset_index()
nullDf.columns = ['col Name','count']
print(nullDf)
printLine()

numricalColName = covidDf.select_dtypes(include = 'number').columns.tolist()
numricalColName.remove('has_covid')
categoricalColName = covidDf.select_dtypes(include = 'object').columns.tolist()

print('Numerical columns name = {0}'.format(numricalColName))
print('Categorical columns name = {0}'.format(categoricalColName))
printLine()

numericalPipelineObj = Pipeline(steps=[
    ('imp', SimpleImputer(strategy='mean')),
    ('scale', MaxAbsScaler())
])

ohePipelineObj = Pipeline(steps=[
    ('ohe', OneHotEncoder(sparse_output=False, drop='first'))
])

ordinalPipelineObj = Pipeline(steps=[
    ('ord', OrdinalEncoder(categories=[['Mild','Strong']]))
])

ctTransObj = ColumnTransformer([
        ('numT', numericalPipelineObj, numricalColName),
        ('oheT', ohePipelineObj, ['gender','city']),
        ('ordT', ordinalPipelineObj, ['cough'])
    ]
    ,remainder='drop'
)

finalPipelineObj = Pipeline(steps = [
    ('preprocessing',ctTransObj),
    ('model', LogisticRegression(C=0.1, solver='lbfgs'))
])

X = covidDf.drop(columns=['has_covid'])
Y = covidDf['has_covid']

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

finalPipelineObj.fit(X_train, Y_train)
print('Feature Name In = {0}'.format(ctTransObj.feature_names_in_))
print('Feature Name Out = {0}'.format(ctTransObj.get_feature_names_out().tolist()))
printLine()

testScore = finalPipelineObj.score(X_test, Y_test)
trainScore = finalPipelineObj.score(X_train, Y_train)
print('Test Score = {0}'.format(testScore * 100))
print('Train Score = {0}'.format(trainScore * 100))
printLine()

param_grid={
    'preprocessing__numT__imp__strategy' : ['mean','median'],
    'preprocessing__numT__scale' : [StandardScaler(), MinMaxScaler(), RobustScaler(), MaxAbsScaler(), PowerTransformer()],
    'model__C' : [0.1, 1],
    'model__solver' : ['lbfgs', 'liblinear']
}

print('Please wait GridSearchCV Is in progress....')
gridSearchObj = GridSearchCV(finalPipelineObj, param_grid, cv = 10)
gridSearchObj.fit(X_train, Y_train)

print('Best Param = {0}'.format(gridSearchObj.best_params_))
print('Best Score = {0}'.format(gridSearchObj.best_score_))
gridDf = DataFrame(gridSearchObj.cv_results_)
gridDf.to_csv('GridSearchCV_Result.csv', index=False)