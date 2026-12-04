from pandas import read_csv, DataFrame, concat
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Lasso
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
print('DataFrame Sample :->')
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

X_train, X_test, Y_train, Y_test = train_test_split(diabetesDf[XColName], diabetesDf[YColName], test_size=0.2, random_state=42)

alphas = [0.001, 0.01, 0.1, 1, 10, 100] #Small to large values of alphas
alphaCount = len(alphas)
subPlotCount = 0
masterDf = DataFrame()
for lambdas in alphas:
    lassoMod = Lasso(alpha=lambdas)
    lassoMod.fit(X_train, Y_train)
    p_target = lassoMod.predict(X_test)
    r2Score = r2_score(y_true=Y_test, y_pred=p_target)
    r2Score = round(r2Score*100, 2)
    coefDict = {'Feature Name': lassoMod.feature_names_in_.tolist(),
                'coefficients': lassoMod.coef_
               }
    coefDf = DataFrame(data=coefDict)
    subPlotCount = subPlotCount + 1
    plt.subplot(alphaCount//3,alphaCount//2, subPlotCount)
    barplot(data=coefDf, x='Feature Name', y='coefficients')
    plt.title('Lasso r2Score={} alpha={}'.format(r2Score, lambdas))
    coefFeatDf = DataFrame(data=[lassoMod.coef_], columns=lassoMod.feature_names_in_.tolist())
    masterDf = concat([masterDf, coefFeatDf], ignore_index=True)
plt.show()

#Note:-> As alpha increased the values of Coefficient started shrink to wards 0 & it will be exactly zero for large value of alpha 
print('Lambda & Coefficient Relation :->')
masterDf.insert(loc=0, column='Lambda', value=alphas)
print(masterDf)
masterDf.to_csv('Lambda_coeff_matrix.csv',index=False) 
printLine()

