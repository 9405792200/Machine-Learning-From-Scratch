from pandas import read_csv, DataFrame
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor,plot_tree
from sklearn.metrics import mean_squared_error,r2_score,root_mean_squared_error,mean_absolute_error
from mlxtend.plotting import plot_decision_regions
from seaborn import pairplot
import matplotlib.pyplot as plt

def printLine():
    print('----------------------------------------------------------------------------------------')

#------------- Read csv file --------------------------------
homePriceDf = read_csv('house_price_data.csv')
shape = homePriceDf.shape
print('Shape of DataFrame = {}'.format(shape))
printLine()
#------------- Display Sample Data ------------------------------
print('Sample Data :->')
print(homePriceDf.sample(10))
printLine()

#--------------- Plot Graph ---------------------------------------
pairplot(data=homePriceDf, diag_kind='kde', x_vars=['Size_sqm','Bedrooms'])
plt.show()

#----------------------- Identify target name & feature name -------------------------
YcolName = 'Price'
XcolName = homePriceDf.columns.tolist()
XcolName.remove(YcolName)
print('XcolName = {}'.format(XcolName))
print('YcolName = {}'.format(YcolName))
printLine()

#-------------------------- Split data in training & testing -------------------------------
X_train, X_test, Y_train, Y_test = train_test_split(homePriceDf[XcolName], homePriceDf[YcolName], test_size=0.3, random_state=0)

#---------------------- DecisionTreeRegressor() Model training-----------------------------------
decTreeRegModel = DecisionTreeRegressor(criterion='squared_error') 
decTreeRegModel.fit(X_train, Y_train)
y_prediction = decTreeRegModel.predict(X_test)
print('Feature names in = {}'.format(decTreeRegModel.feature_names_in_.tolist())) #feature_names_in_  return input feature name used during model training
print('Feature importances = {}'.format(decTreeRegModel.feature_importances_.tolist())) #feature_importances_ return importances of feature
print('Depth of Decision Tree = {}'.format(decTreeRegModel.get_depth())) #Return the depth of the decision tree.
print('No.of Leaves of the decision tree = {}'.format(decTreeRegModel.get_n_leaves()))#Return the number of leaves of the decision tree.
printLine()
#------------------ Provide query point to get prediciton ----------------------------------------
sizeSqm = 100
bedrooms = 2
testDf = DataFrame(data=[[sizeSqm, bedrooms]], columns=['Size_sqm','Bedrooms'])
price = decTreeRegModel.predict(testDf)
print('Price For Size Square Meter ={} Bedrooms = {} Price = {}'.format(testDf['Size_sqm'].to_numpy(), testDf['Bedrooms'].to_numpy(), price))
#------------------------------ Performance metrics -----------------------------------------------
meamSqrError = mean_squared_error(y_true=Y_test, y_pred=y_prediction)
rootMeanSqrError = root_mean_squared_error(y_true=Y_test, y_pred=y_prediction)
meanAbsError = mean_absolute_error(y_true=Y_test, y_pred=y_prediction)
r2Score = r2_score(y_true=Y_test, y_pred=y_prediction)
print('DecisionTreeClassifier Model Mean Squared Error = {} Unit^2'.format(meamSqrError))
print('DecisionTreeClassifier Model Root Mean Squared Error = {} Unit'.format(rootMeanSqrError))
print('DecisionTreeClassifier Model Mean Absolute Error = {} Unit'.format(meanAbsError))
print('DecisionTreeClassifier Model r2_score = {}'.format(r2Score))
printLine()
#-------------------- Plot decision tree ----------------------------------------------
plot_tree(decision_tree=decTreeRegModel, feature_names=decTreeRegModel.feature_names_in_, filled=True)
plt.show()