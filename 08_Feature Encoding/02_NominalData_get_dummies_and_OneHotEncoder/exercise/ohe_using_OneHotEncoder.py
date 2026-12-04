from pandas import read_csv,DataFrame, concat
from sklearn.preprocessing import OneHotEncoder

carDf = read_csv('cars.csv')
print(carDf.sample(10))
print('---------------------------------------------------------------------------------')
print(carDf.info())
print('---------------------------------------------------------------------------------')
uniqueBrand = carDf['brand'].unique().tolist()
uniqueFuel  = carDf['fuel'].unique().tolist()
uniqueOwner = carDf['owner'].unique().tolist()
print('Unique Brand Count = {0} with Values = {1}'.format(len(uniqueBrand), uniqueBrand))
print('Unique Fuel Count = {0} with Values = {1}'.format(len(uniqueFuel), uniqueFuel))
print('Unique Owner Count = {0} with Values = {1}'.format(len(uniqueOwner), uniqueOwner))
print('---------------------------------------------------------------------------------')

carBrandCountDf = carDf['brand'].value_counts().reset_index()
carFuelCountDf = carDf['fuel'].value_counts().reset_index()
carOwnerCountDf = carDf['owner'].value_counts().reset_index()

print("Brand Value Count ==>")
print(carBrandCountDf)
print('---------------------------------------------------------------------------------')

print("Fuel Value Count ==>")
print(carFuelCountDf)
print('---------------------------------------------------------------------------------')

print("Owner Value Count ==>")
print(carOwnerCountDf)
print('---------------------------------------------------------------------------------')

#OneHotEncoding on 'brand','fuel','owner' with dummy variable trap
oheobj = OneHotEncoder(sparse_output=False) #Create OneHotEncoder obj with sparse_output=False to get numpy array
oheobj.fit(carDf[['brand','fuel','owner']]) #fit data with Nominal categorical data here 'brand','fuel','owner'
encDataArray = oheobj.transform(carDf[['brand','fuel','owner']]) #Collect numpy array for encoded value
print('Encoded Data Shape with dummy variable trap = {0}'.format(encDataArray.shape))

encodedColNames = oheobj.get_feature_names_out()#To get columns names after encoding

encDataDf = DataFrame(data = encDataArray, columns=encodedColNames)
carFullDf = concat(objs=[carDf, encDataDf], axis=1)
carFullDf.to_csv('car_OneHotEncoder_with_DummyVariableTrap.csv', index=False)


#OneHotEncoding on 'brand','fuel','owner' without dummy variable trap
oheobj = OneHotEncoder(sparse_output=False, drop='first') #Create OneHotEncoder obj with sparse_output=False to get numpy array
oheobj.fit(carDf[['brand','fuel','owner']]) #fit data with Nominal categorical data here 'brand','fuel','owner'
encDataArray = oheobj.transform(carDf[['brand','fuel','owner']]) #Collect numpy array for encoded value
print('Encoded Data Shape without dummy variable trap= {0}'.format(encDataArray.shape))

encodedColNames = oheobj.get_feature_names_out()#To get columns names after encoding

encDataDf = DataFrame(data = encDataArray, columns=encodedColNames)
carFullDf = concat(objs=[carDf, encDataDf], axis=1)
carFullDf.to_csv('car_OneHotEncoder_without_DummyVariableTrap.csv', index=False)
