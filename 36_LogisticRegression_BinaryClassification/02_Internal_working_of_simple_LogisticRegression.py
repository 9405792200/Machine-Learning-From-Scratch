from pandas import read_csv, DataFrame
from sklearn.linear_model import LogisticRegression
from numpy import ones, exp
from seaborn import scatterplot
import matplotlib.pyplot as plt

def printLine():
    print('---------------------------------------------------------------')

class myLogisticRegression:
    def __init__(self, epocs=1000, learnigRate=0.001):
        self.coef = None
        self.intercept = None
        self.epocs = epocs
        self.eta = learnigRate
        
        self.tempCoef = [] #Used to plot graph
        self.tempIntercept = [] #Used to plot graph
    
    def fit(self, X_train, Y_train):
        X_train = DataFrame(data=X_train, columns=['study hr'])        
        X_train.insert(loc=0, column='one', value=1) #Add 1 at start of DataFrame to calculate intercept
        n = X_train.shape[0] #To get number of rows 
        m = X_train.shape[1] #To get number of columns
        self.coef = ones(m)       
        
        for index in range(1, self.epocs + 1):
            z = self.coef @ X_train.T    #Linear equation line b0 + b1*x1 + b2*x2 + ..+ bn*xn           
            Y_hat = 1 / (1 + exp(-z))    #Predicted value of Y using sigmoid function           
            lossFunc_Derivative_wrt_coef = -1/n * (Y_train - Y_hat) @ X_train # Loss function w.r.t coefficient            
            self.coef = self.coef - self.eta * lossFunc_Derivative_wrt_coef #One step towards slope
            self.tempCoef.append(self.coef.tolist()[0])
            self.tempIntercept.append(self.coef.tolist()[1:])
            
        self.intercept = self.coef.tolist()[0]
        self.coef = self.coef.tolist()[1:]        

def plotGraph(df, logRegObj):        
    plt.subplot(1,3,1)    
    scatterplot(data=df, x='study hr', y='result', hue='result', marker='*')
    boundaryPoint = - logRegObj.intercept / logRegObj.coef[0]
    boundaryPoint = round(boundaryPoint, 2)
    plt.plot([boundaryPoint, boundaryPoint], [df['result'].min(), df['result'].max()], label='Boundary line={}'.format(boundaryPoint))
    plt.legend()
    
    plt.subplot(1,3,2)    
    plt.plot(logRegObj.tempIntercept)
    plt.ylabel('Intercept')
    plt.xlabel('Epocs')
    
    plt.subplot(1,3,3)    
    plt.plot(logRegObj.tempCoef)
    plt.ylabel('Coefficient')
    plt.xlabel('Epocs')
    
    plt.show()
    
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

#-------------------- Code for LogisticRegression() provided by sklearn -----------------------------
logRegModel = LogisticRegression(solver='lbfgs', max_iter=100) #To create LogisticRegression() model object
logRegModel.fit(studyDf[XColName], studyDf[YColName])              #Fit model with train data
studyDf['predict'] = logRegModel.predict(studyDf[XColName]) #Get prediction from model
print('LogisticRegression() Model output :->')
print('Feature Name = {}'.format(logRegModel.feature_names_in_)) #To get input feature name
print('classes      = {}'.format(logRegModel.classes_))          #A list of class labels known to the classifier
print('Coefficient  = {}'.format(logRegModel.coef_))             #To get coefficient of input feature
print('Intercept    = {}'.format(logRegModel.intercept_))        #To get intercept point 
printLine()

#----------------------- code for LogisticRegression() using Gradient Descent -----------------------
myLogRegObj = myLogisticRegression(epocs=80000, learnigRate=32)
myLogRegObj.fit(studyDf['study hr'], studyDf['result'])
print('By Gradient Descent Algorithm :->')
print('final coefficient = {0}'.format(myLogRegObj.coef))
print('final intercept = {0}'.format(myLogRegObj.intercept))   
printLine() 
plotGraph(df=studyDf, logRegObj=myLogRegObj)