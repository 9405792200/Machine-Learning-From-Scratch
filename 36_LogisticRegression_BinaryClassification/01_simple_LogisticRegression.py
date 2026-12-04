from pandas import read_csv
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from mlxtend.plotting import plot_decision_regions
from seaborn import scatterplot
import matplotlib.pyplot as plt


def printLine():
    print('---------------------------------------------------------------')

studyDf = read_csv('studyData.csv')
shape = studyDf.shape
print('Shape of DataFrame = {}'.format(shape))
printLine()
print(studyDf.sample(10))
printLine()

YColName = 'result'
XColName = studyDf.columns.tolist()
XColName.remove(YColName)
print('XColName = {}'.format(XColName))
print('YColName = {}'.format(YColName))
printLine()

X_train, X_test, Y_train, Y_test = train_test_split(studyDf[XColName], studyDf[YColName], test_size=0.2, random_state=42)

logRegModel = LogisticRegression() #To create LogisticRegression() model object
logRegModel.fit(X_train, Y_train)              #Fit model with train data
studyDf['predict'] = logRegModel.predict(studyDf[XColName]) #Get prediction from model

print(dir(logRegModel))
printLine()

print('LogisticRegression() Model output :->')
print('Feature Name = {}'.format(logRegModel.feature_names_in_)) #To get input feature name
print('Coefficient  = {}'.format(logRegModel.coef_))             #To get coefficient of input feature
print('Intercept    = {}'.format(logRegModel.intercept_))        #To get intercept point 
print('classes      = {}'.format(logRegModel.classes_))          #A list of class labels known to the classifier
printLine()

slope_m = -(logRegModel.intercept_[0]/logRegModel.coef_[0][0]) #β0+β1*m=0 i.e m = -(β0/β1)
slope_m = round(slope_m, 2)

scatterplot(data=studyDf, x='study hr', y='result', marker='*', hue='result')
plt.plot([slope_m, slope_m], [studyDf['result'].min(), studyDf['result'].max()], label='Decision Boundary at x ={}'.format(slope_m), color='red')
plt.legend()
plt.show()

#plot_decision_regions() - Is used to visualize the decision boundaries of a classifier in a 2D feature space.
pltDecRegion = plot_decision_regions(studyDf[XColName].to_numpy(), studyDf[YColName].to_numpy(), clf=logRegModel)
pltDecRegion.plot()
plt.xlabel('study hr')
plt.title('Logistic Regression Decision Regions')
plt.show()