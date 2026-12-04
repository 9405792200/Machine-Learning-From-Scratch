from pandas import read_csv, concat, DataFrame
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer

covidDf = read_csv('covid_toy.csv')
colNames = covidDf.columns.tolist()
print('Column Names In Covid_toy file = {0}'.format(colNames))
print('--------------------------------------------------------------------------------------------------')
print(covidDf.sample(10))
print('--------------------------------------------------------------------------------------------------')
covidDfNullInfo = covidDf.isnull().sum().reset_index()
print('Missing Value Count Per Column ==> ')
print(covidDfNullInfo)
print('--------------------------------------------------------------------------------------------------')

genderUniqueValue = covidDf['gender'].unique()
coughUniqueValue = covidDf['cough'].unique()
cityUniqueValue = covidDf['city'].unique()
hasCovidUniqueValue = covidDf['has_covid'].unique()
print('Unique Value For Gender = {0}'.format(genderUniqueValue))
print('Unique Value For Cough = {0}'.format(coughUniqueValue))
print('Unique Value For City = {0}'.format(cityUniqueValue))
print('Unique Value For has covid = {0}'.format(hasCovidUniqueValue))
print('--------------------------------------------------------------------------------------------------')

#As my Data has categorical data columns gender, cough, city, has_covid. 
#Here gender,city column is Nominal categorical data hence we use OneHotEncoder() class for dummy variable
#Here cough column is Ordinal categorical data hence we use OrdinalEncoder() class for encoding
#Here has_covid column is label categorical data here we use LabelEncoder() class for encoding

#---------------------------------------- If we don't know ColumnTransformer -------------------------------
#fever column has missing value, just calculate mean value & fill NA/NaN value with that mean value 
#For this python provide SimpleImputer() clasds- Univariate imputer for completing missing values with simple strategies. 
simImpObj = SimpleImputer(strategy='mean')
covidDf['fever'] = simImpObj.fit_transform(covidDf[['fever']])

#for column 'has_covid' use LabelEncoder()
labEncObj = LabelEncoder()
hasCovidEncData = labEncObj.fit_transform(covidDf['has_covid'])
covidDf['has_covid_enc'] = hasCovidEncData

#for column 'cough'  use OrdinalEncoder()
ordEcnObj = OrdinalEncoder(categories=[['Mild','Strong']])
coughEncData = ordEcnObj.fit_transform(covidDf[['cough']])
covidDf['cough_enc'] = coughEncData

#for column 'gender' & 'city' use OneHotEncoder()
oheEncObj = OneHotEncoder(sparse_output=False)
catEncDataArray = oheEncObj.fit_transform(covidDf[['gender','city']])
catEncDf = DataFrame(data = catEncDataArray, columns = oheEncObj.get_feature_names_out())

covidDfWithEnc = concat(objs=[covidDf, catEncDf], axis=1)
covidDfWithEnc.to_csv('covid_without_ColumnTransformer.csv' ,index=False)
#---------------------------------------- If we know ColumnTransformer,No need to do above code -------------------------------
covidDf = read_csv('covid_toy.csv')
#Applies transformers to columns of an array or pandas DataFrame using ColumnTransformer() class
#transformers=List of (name, transformer, columns) tuples specifying the transformer objects to be applied to subsets of the data
colTransObj = ColumnTransformer(
    transformers=[
        ('simImpObj', SimpleImputer(strategy='mean'), ['fever']),
        #('labEncObj', LabelEncoder(), ['has_covid']), Commented because LabelEncoder is not directly supported in ColumnTransformer()  
        ('ordEcnObj', OrdinalEncoder(categories=[['Mild','Strong']]), ['cough']),
        ('oheEncObj', OneHotEncoder(sparse_output=False), ['gender','city'])
    ], 
    remainder='drop'
)
covidColTransArray = colTransObj.fit_transform(covidDf)
covidDfWithColTrans = DataFrame(data = covidColTransArray, columns=colTransObj.get_feature_names_out()) 
covidDfWithColTrans = concat(objs=[covidDf, covidDfWithColTrans], axis=1)
covidDfWithColTrans.to_csv('covid_with_ColumnTransformer.csv', index=False)