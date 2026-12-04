from pandas import read_csv
from sklearn.preprocessing import PolynomialFeatures    
from sklearn.linear_model import LogisticRegression  
from sklearn.metrics import accuracy_score   
from sklearn.model_selection import train_test_split                         
from seaborn import scatterplot
import matplotlib.pyplot as plt

def printLine():
    print('--------------------------------------------------------------------')

def modelPlotGraph(data):
    YcolName = 'target'
    XcolName = data.columns.tolist()
    XcolName.remove(YcolName)
    print('XcolName = {}'.format(XcolName))
    print('YcolName = {}'.format(YcolName))
    printLine()

    degrees = [1,2,3,4,5,6]
    for deg in degrees:
        polyFetObj = PolynomialFeatures(degree=deg) #Generate new polynomial and interaction features from input test data.
        newPolyFeature = polyFetObj.fit_transform(data[XcolName]) # new features are created by PolynomialFeatures, so that it can be used to train model
        X_tain, X_test, Y_train, Y_test = train_test_split(newPolyFeature, data[YcolName], test_size=0.3, random_state=30) #split newPolyFeature into training & testing set 
        logRegModel = LogisticRegression(max_iter=1000)
        logRegModel.fit(X_tain, Y_train)
        y_pred = logRegModel.predict(X_test)
        score = accuracy_score(y_true=Y_test, y_pred=y_pred)
        print('Score Using PolynomialFeatures For Degree={} Score={}'.format(deg, score))        

ushapeDf = read_csv('ushape.csv')
shape = ushapeDf.shape
print('Shape of DataFrame = {}'.format(shape))
printLine()
ushapeDf['target'] = ushapeDf['target'].astype(dtype='int')
print(ushapeDf.sample(10))
printLine()

scatterplot(data=ushapeDf, x='Feature1', y='Feature2', hue='target')
plt.title('Original Data')
plt.show()

modelPlotGraph(ushapeDf)
printLine()