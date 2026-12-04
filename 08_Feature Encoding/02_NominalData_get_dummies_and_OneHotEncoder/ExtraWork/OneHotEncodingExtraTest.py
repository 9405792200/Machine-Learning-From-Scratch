from pandas import read_csv,DataFrame,concat
from sklearn.preprocessing import OneHotEncoder

carDf = read_csv('cars.csv')
print(carDf.sample(10))
print('--------------------------------------------------------------------------------')
uniqueBrand = carDf['brand'].unique().tolist()
uniqueFuel  = carDf['fuel'].unique().tolist()
uniqueOwner = carDf['owner'].unique().tolist()
print('Unique Brand Count = {0} with Values = {1}'.format(len(uniqueBrand), uniqueBrand))
print('Unique Fuel Count = {0} with Values = {1}'.format(len(uniqueFuel), uniqueFuel))
print('Unique Owner Count = {0} with Values = {1}'.format(len(uniqueOwner), uniqueOwner))
print('--------------------------------------------------------------------------------')
brandCountDf = carDf['brand'].value_counts().reset_index()
print(brandCountDf)
print('--------------------------------------------------------------------------------')

#Here I want to assign brand to 'Uncommon' if Brand count < 100
threshold = 100
uncommonBrand = brandCountDf[brandCountDf['count'] < threshold]['brand'].tolist() #Find brand names with has count < 100
print('Uncommon Brand = {0}'.format(uncommonBrand))
print('--------------------------------------------------------------------------------')
carDf['brand'] = carDf['brand'].replace(to_replace = uncommonBrand, value='Uncommon')#To replace uncommonBrand with string 'Uncommon'
brandCountDf = carDf['brand'].value_counts().reset_index()
print(brandCountDf)
print('--------------------------------------------------------------------------------')

#OneHotEncoder Start from here 
oheObj = OneHotEncoder(sparse_output=False) #Set sparse_output=False to get numpy array
oheDataArray = oheObj.fit_transform(carDf[['brand','fuel','owner']])
oheDf = DataFrame(data=oheDataArray, columns=oheObj.get_feature_names_out())
print('Shape of DataFrame After OneHotEncoder = {0}'.format(oheDf.shape))

carDf = concat(objs=[carDf, oheDf], axis = 1)

carDf.to_csv('car_Custom_OneHotEncoding.csv', index=False)