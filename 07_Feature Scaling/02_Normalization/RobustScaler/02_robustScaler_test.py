from pandas import read_csv
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

socNetDf = read_csv('Social_Network_Ads.csv')

X = socNetDf[['Age','EstimatedSalary']]#independent featute 
Y = socNetDf['Purchased'] #Dependent feature

robSecObj = RobustScaler()  #To create object of class RobustScaler()
robSecObj.fit(X)            #Fit actual data, here it will calculate median & IQR 
X_scale = robSecObj.transform(X) #To trasform data in RobustScaler

#Model performance on scale data 
X_train, X_test, Y_train, Y_test = train_test_split(X_scale, Y, test_size = 0.2)
model = LogisticRegression()
model.fit(X_train, Y_train)
score = model.score(X_test, Y_test)
print('Model Score with Scale Value = {0}'.format(score * 100))

#Model performance on actual data 
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size = 0.2)
model = LogisticRegression()
model.fit(X_train, Y_train)
score = model.score(X_test, Y_test)
print('Model Score without Scale Value = {0}'.format(score * 100))