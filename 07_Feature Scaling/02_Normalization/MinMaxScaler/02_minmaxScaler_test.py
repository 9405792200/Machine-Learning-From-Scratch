from pandas import read_csv 
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

socNetDf = read_csv('Social_Network_Ads.csv')

X = socNetDf[['Age','EstimatedSalary']] #Independent Feature 
Y = socNetDf['Purchased']               #Dependent Feature

minmaxScrObj = MinMaxScaler()       #To create object of class MinMaxScaler()
minmaxScrObj.fit(X)                 #Fit actual data , here it will calculate min & max value 
X_Scale = minmaxScrObj.transform(X) #To trasform data in MinMaxScaler

#Model performance on Scale Data 
X_train, X_test, Y_train, Y_test = train_test_split(X_Scale,Y, test_size = 0.2)
logRegObj = LogisticRegression()
logRegObj.fit(X_train, Y_train)
score = logRegObj.score(X_test, Y_test)
print('Model Score with Scale Value = {0}'.format(score * 100))

#Model performance on Actual data
X_train, X_test, Y_train, Y_test = train_test_split(X,Y, test_size = 0.2)
logRegObj = LogisticRegression()
logRegObj.fit(X_train, Y_train)
score = logRegObj.score(X_test, Y_test)
print('Model Score without Scale Value = {0}'.format(score * 100))