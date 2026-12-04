from pandas import read_csv, DataFrame
from sklearn.preprocessing import StandardScaler, MinMaxScaler,RobustScaler, MaxAbsScaler, PowerTransformer 
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split,GridSearchCV

def printLine():
    print('---------------------------------------------------------------------------------')

concreteDf = read_csv('concrete_data.csv')
print(concreteDf.sample(10))
printLine()

print('Null information :->')
nullDf = concreteDf.isnull().sum().reset_index()
nullDf.columns = ['col Name','count']
print(nullDf)
printLine()

numricalColName = concreteDf.select_dtypes(include = 'number').columns.tolist()
numricalColName.remove('Strength')

print('Numerical columns name = {0}'.format(numricalColName))
printLine()

numericalPipelineObj = Pipeline(steps=[     
     ('scale', PowerTransformer())
])

ctTransObj = ColumnTransformer([
        ('numT', numericalPipelineObj, numricalColName),        
    ]
    ,remainder='drop'
)

finalPipelineObj = Pipeline(steps = [
    ('preprocessing',ctTransObj),
    ('model', LinearRegression(fit_intercept=True, positive=False))
])

X = concreteDf.drop(columns=['Strength'])
Y = concreteDf['Strength']

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

finalPipelineObj.fit(X_train, Y_train)
print('Feature Name In = {0}'.format(ctTransObj.feature_names_in_.tolist()))
print('Feature Name Out = {0}'.format(ctTransObj.get_feature_names_out().tolist()))
printLine()

testScore = finalPipelineObj.score(X_test, Y_test)
trainScore = finalPipelineObj.score(X_train, Y_train)
print('Test Score = {0}'.format(testScore * 100))
print('Train Score = {0}'.format(trainScore * 100))
printLine()

param_grid={    
    'preprocessing__numT__scale' : [StandardScaler(), MinMaxScaler(), RobustScaler(), MaxAbsScaler(), PowerTransformer()],
    'model__fit_intercept' : [True, False],
    'model__positive' : [True, False]
}

print('Please wait GridSearchCV Is in progress....')
gridSearchObj = GridSearchCV(finalPipelineObj, param_grid, cv = 10)
gridSearchObj.fit(X_train, Y_train)

print('Best Param = {0}'.format(gridSearchObj.best_params_))
print('Best Score = {0}'.format(gridSearchObj.best_score_))
gridDf = DataFrame(gridSearchObj.cv_results_)
gridDf.to_csv('GridSearchCV_Result.csv', index=False)
printLine()