from pandas import read_csv, DataFrame, concat
from sklearn.preprocessing import OneHotEncoder

homepriceDf = read_csv('homeprices.csv')
columnNames = homepriceDf.columns.tolist()
print('Column Names = {0}'.format(columnNames))
print('Unique Values for town = {0}'.format(homepriceDf['town'].unique()))
print('--------------------------------------------------------------------------------------------------------------')
#Here I have 'town' independent Nominal varible, so here we use OneHotEncoding using oneHotEncoder() class in sklearn
#oneHotEncoding is technique where we convert categorical data into dummay indicator variable

ohe = OneHotEncoder(sparse_output=False)
#Here Categorical variable 'town' converted into dummay/indicator variable. Set sparse_output=False to get numpy array
ohe.fit(homepriceDf[['town']]) #fit() method on town data for OneHotEncoding
oheDataArray = ohe.transform(homepriceDf[['town']]) #Transform that data in dummay/indicator variable as 1/0
#It will give 2d numpy array which has 3 column for 'town' as it has 3 unique value with data 1/0

columnsNames = ohe.get_feature_names_out() #Get output feature names for transformation
print('After OneHotEncoder Col Names = {0}'.format(columnsNames))

#To convert numpy array into data frame
oheDf = DataFrame(data = oheDataArray, columns=columnsNames)
homepriceDf = concat(objs=[homepriceDf, oheDf], axis = 1) #To concat data side by side that is columns 

print(homepriceDf.sample(10))
homepriceDf.to_csv('homeprices_OneHotEncoder.csv', index=False)
