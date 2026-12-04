from pandas import read_csv, DataFrame, concat
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from seaborn import barplot
import matplotlib.pyplot as plt 

def printLine():
    print('------------------------------------------------------------------------------------')

diabetesDf = read_csv('diabetes.csv')
printLine()
shape = diabetesDf.shape
print('diabetesDf shape = {}'.format(shape))
printLine()
print('DataFame Sample :->')
print(diabetesDf.sample(5))
printLine()

nullInfoDf = diabetesDf.isnull().sum().reset_index()
nullInfoDf.columns = ['Col Name','Count']
print('Null Information :->')
print(nullInfoDf)
printLine()

YColName = 'target'
XColName = diabetesDf.columns.tolist()
XColName.remove(YColName)
print('XColName = {}'.format(XColName))
print('YColName = {}'.format(YColName))
printLine()

X_train, X_test, Y_train, Y_test = train_test_split(diabetesDf[XColName], diabetesDf[YColName], test_size=0.2)

alphas = [0, 10, 100, 1000, 2000, 3000] #Small to large values of alphas
alphaCount = len(alphas)
subCountPlot = 0
masterCoeffDf = DataFrame()
for lambdas in alphas:
    ridRegModel = Ridge(alpha=lambdas)
    ridRegModel.fit(X_train, Y_train)
    Y_pred = ridRegModel.predict(X_test)
    r2Score = r2_score(y_true=Y_test, y_pred=Y_pred)
    r2Score = round(r2Score*100, 2)
    coeffDfDict = {'Feature Name':ridRegModel.feature_names_in_,
                   'Coefficient':  ridRegModel.coef_
                   }    
    coeffDf = DataFrame(coeffDfDict)     
    subCountPlot = subCountPlot + 1    
    plt.subplot(alphaCount//3, alphaCount//2, subCountPlot)
    barplot(data=coeffDf, x='Feature Name', y='Coefficient')
    plt.title('alpha={} r2_score={}'.format(lambdas, r2Score))
    coefFetDf = DataFrame(data=[ridRegModel.coef_], columns=ridRegModel.feature_names_in_.tolist())
    masterCoeffDf = concat([masterCoeffDf, coefFetDf])
plt.show()    

#Note:-> As alpha increased the values of Coefficient started shrink to wards 0 (Not exactly zero). It will be never zero 
print('Lambda & Coefficient Relation :->')
lambdaDf = DataFrame(data=alphas, columns=['lambda'])
masterCoeffDf = concat([lambdaDf, masterCoeffDf.reset_index(drop=True)], axis=1) 
print(masterCoeffDf)
masterCoeffDf.to_csv('Lambda_coeff_matrix.csv',index=False) 
printLine()