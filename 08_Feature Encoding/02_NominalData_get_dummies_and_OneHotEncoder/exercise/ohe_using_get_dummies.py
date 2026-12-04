from pandas import read_csv, get_dummies 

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

carDummyDf = get_dummies(data=carDf, columns=['brand','fuel','owner'], dtype=int)
print(carDummyDf.sample(10))
print('Shape of Data = {0}'.format(carDummyDf.shape))
carDummyDf.to_csv('car_get_dummies_with_DummyVariableTrap.csv', index=False)
print('-------------------------------------------------------------------------------------')
carDummyDf = get_dummies(data=carDf, columns=['brand','fuel','owner'], dtype=int, drop_first=True)
#here set drop_first = True to avoid dummy variable trap, it will remove first column from each category of brand, fuel, owner
print(carDummyDf.sample(10))
print('Shape of Data = {0}'.format(carDummyDf.shape))
carDummyDf.to_csv('car_get_dummies_without_DummyVariableTrap.csv', index=False)