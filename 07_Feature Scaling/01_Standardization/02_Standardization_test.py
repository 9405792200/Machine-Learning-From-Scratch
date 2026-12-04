from pandas import read_csv
from sklearn.preprocessing import StandardScaler 
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression 

socNetDf = read_csv('Social_Network_Ads.csv')
X = socNetDf[['Age','EstimatedSalary']] #Independent Feature 
Y = socNetDf['Purchased'] #Dependent feature 
 
scalarObj = StandardScaler()        # To create StandardScaler() object
scalarObj.fit(X)                    # Fit actual data , here it will calculate mean & standard deviation 
X_scale = scalarObj.transform(X)    # To tranform data 

#Model performance on Scale data 
X_train, X_test, Y_train, Y_test = train_test_split(X_scale, Y, test_size=0.2) #To split data in training set & testing set
model = LogisticRegression() #To create LogisticRegression() object
model.fit(X_train, Y_train)
score = model.score(X_test, Y_test)
print("Model Score with Scale Value = {0}".format(score * 100))

#Model performance on Actual data
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2)
model = LogisticRegression()
model.fit(X_train, Y_train)
score = model.score(X_test, Y_test)
print("Model Score without Scale Value = {0}".format(score * 100))



