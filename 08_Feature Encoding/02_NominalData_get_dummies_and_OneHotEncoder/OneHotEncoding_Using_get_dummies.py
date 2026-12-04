from pandas import read_csv,get_dummies

homepriceDf = read_csv('homeprices.csv')
columnNames = homepriceDf.columns.tolist()
print('Column Names = {0}'.format(columnNames))
print('Unique Values for town = {0}'.format(homepriceDf['town'].unique()))
print('--------------------------------------------------------------------------------------------------------------')
#Here I have 'town' independent Nominal varible, so here we use OneHotEncoding using Pandas get_dummies()
#oneHotEncoding is technique where we convert categorical data into dummay indicator variable

homepriceDummyDf = get_dummies(data = homepriceDf, columns=['town'], dtype=int)
#Here Categorical variable 'town' converted into dummay/indicator variable. dtype- Data type for new columns,Only a single dtype is allowed
#It will add 3 new column for 'town' as it has 3 unique value (town_monroe township, town_robinsville, town_west windsor)with data 1/0  

homepriceDummyDf['town'] = homepriceDf['town'] #To add orinal column 'town' to dummay variable dataframe 
columnOrder = columnNames + ['town_monroe township','town_robinsville','town_west windsor']
homepriceDummyDf =  homepriceDummyDf[columnOrder]

print(homepriceDummyDf.sample(10))
homepriceDummyDf.to_csv('homeprices_get_dummies.csv', index=False)

