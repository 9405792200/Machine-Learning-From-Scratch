from pandas import read_csv
from sklearn.preprocessing import OrdinalEncoder
from sklearn.preprocessing import LabelEncoder

customerDf = read_csv('customer.csv')
print("Column Names = {0}".format(customerDf.columns))
uniqueReview = customerDf['review'].unique()
uniqueEducation = customerDf['education'].unique()
print('Review = {0}'.format(uniqueReview))
print('Education = {0}'.format(uniqueEducation))
print('------------------------------------------------------------------------------------------')

#Here column review & education has some order, so here we will use OrdinalEncoder
#Also column age, review, education are independent variables  

#OrdinalEncoder for fearure 'review'
ordEncObj = OrdinalEncoder(categories=[['Poor','Average','Good']])#Here we need to provide categories in ascending order , so that data can be transform from 0 to n-1 categories
#Here Poor=0, Average=1, Good=2
ordEncObj.fit(customerDf[['review']])
ordinalReviewData = ordEncObj.transform(customerDf[['review']])
customerDf['review encoding'] = ordinalReviewData;

#OrdinalEncoder for fearure 'education'
ordEncObj = OrdinalEncoder(categories=[['School','UG','PG']])#Here we need to provide categories in ascending order, so that data can be transform from 0 to n-1 categories
#Here School=0, UG=1, PG=2
ordEncObj.fit(customerDf[['education']])
ordinalEducationData = ordEncObj.transform(customerDf[['education']])
customerDf['education encoding'] = ordinalEducationData;

#LabelEncoder for output/Target feature 'purchased'
labEncObj = LabelEncoder() #Encode target labels with value between 0 and n_classes-1. 
labEncObj.fit(customerDf['purchased'])
customerDf['purchased encoding'] = labEncObj.transform(customerDf['purchased'])

print(customerDf.sample(10))

customerDf.to_csv('customer_ordinal_label_encoder.csv', index = False)