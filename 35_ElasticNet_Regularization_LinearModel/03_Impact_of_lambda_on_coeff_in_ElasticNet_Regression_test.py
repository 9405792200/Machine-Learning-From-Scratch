from pandas import read_csv, DataFrame, concat
from sklearn.model_selection import train_test_split
from sklearn.linear_model import ElasticNet
from sklearn.metrics import r2_score
from seaborn import barplot
import matplotlib.pyplot as plt

def printLine():
    print('-------------------------------------------------------------------------')

diabetesDf = read_csv('diabetes.csv')
shape = diabetesDf.shape
printLine()
print('Shape of Dataframe = {}'.format(shape))
printLine()
print(diabetesDf.sample(10))
printLine()

YColName = 'target'
XColName = diabetesDf.columns.tolist()
XColName.remove(YColName)
print('XColName = {}'.format(XColName))
print('YColName = {}'.format(YColName))
printLine()

X_train, X_test, Y_train, Y_test = train_test_split(diabetesDf[XColName], diabetesDf[YColName], test_size=0.2, random_state=42)

alphas = [0.001, 0.01, 0.1, 1, 5, 20] #Small to large values of alphas
alphaCount = len(alphas)
subPlotCount = 0
masterDf = DataFrame()
for lambdas in alphas:
    elasticNetObj = ElasticNet(alpha=lambdas, l1_ratio=0.2) #AS l1_ratio is 0.2 means (20% Lasso) & 80% Ridge
    elasticNetObj.fit(X_train, Y_train)
    y_predict = elasticNetObj.predict(X_test)
    r2Score = r2_score(y_true=Y_test, y_pred=y_predict)   
    r2Score=round(r2Score*100,2)    
    coefFetDist = {'Feature Name':elasticNetObj.feature_names_in_, 'Coefficients':elasticNetObj.coef_}
    coefFetDf = DataFrame(data=coefFetDist)
    alphaDf = DataFrame(data=[elasticNetObj.coef_], columns=elasticNetObj.feature_names_in_.tolist())
    alphaDf['r2Score'] = r2Score
    masterDf = concat([masterDf, alphaDf])
    subPlotCount = subPlotCount + 1
    plt.subplot(alphaCount//3, alphaCount//2, subPlotCount)
    barplot(data=coefFetDf, x='Feature Name', y='Coefficients')
    plt.title('ElasticNet alpha={} r2Score={}'.format(lambdas, r2Score))    

plt.show()
masterDf.insert(loc=0, column='Lambda', value=alphas)
masterDf.to_csv('Lambda_coeff_matrix.csv', index=False)