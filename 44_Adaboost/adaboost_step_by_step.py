from pandas import DataFrame
from sklearn.tree import DecisionTreeClassifier,plot_tree
from mlxtend.plotting import plot_decision_regions
from numpy import log, exp
import matplotlib.pyplot as plt


def printLine():
    print('--------------------------------------')

def printDF(dataDf):
    print(dataDf)
    printLine()

dataDf = DataFrame()
dataDf['X1'] =  [1,2,3,4,5,6,6,7,9,9]
dataDf['X2'] =  [5,3,6,8,1,9,5,8,9,2]
dataDf['label'] =[1,1,0,1,0,1,0,1,0,0]
printDF(dataDf)

YColName = 'label'
XColName = dataDf.columns.tolist()
XColName.remove(YColName)

totalSample = dataDf.shape[0]
print('Total Number of Records = {}'.format(totalSample))
printLine()
dataDf['weight'] = 1/totalSample
printDF(dataDf)

print('XColName = {}'.format(XColName))
print('YColName = {}'.format(YColName))
printLine()

decTreeClfModel = DecisionTreeClassifier(max_depth=1) #As max_depth=1 i.e Decision stump
decTreeClfModel.fit(dataDf[XColName], dataDf[YColName]) #Train weak learner
dataDf['y_pred'] = decTreeClfModel.predict(dataDf[XColName])
printDF(dataDf)
plot_tree(decTreeClfModel, feature_names=decTreeClfModel.feature_names_in_)
plt.show()

plot_decision_regions(dataDf[XColName].to_numpy(), dataDf[YColName].to_numpy(), decTreeClfModel)
plt.show()

#Calculate model error
error = 0
for eachrow in dataDf.itertuples():
    if (eachrow.label != eachrow.y_pred):
        error = error + eachrow.weight 

#Calculate alpha values
modelWeight_alpha = 1/2 * log((1-error)/error)  

#Update sample weight
for index, eachrow in dataDf.iterrows():
    if eachrow['label'] == eachrow['y_pred']:
        dataDf.at[index, 'weight'] = eachrow['weight'] * exp(-modelWeight_alpha)
    else:
        dataDf.at[index, 'weight'] = eachrow['weight'] * exp(modelWeight_alpha)
        
toNormalizeSum = dataDf['weight'].sum()
dataDf['weight'] = dataDf['weight']/toNormalizeSum
printDF(dataDf)
print(dataDf['weight'].sum())