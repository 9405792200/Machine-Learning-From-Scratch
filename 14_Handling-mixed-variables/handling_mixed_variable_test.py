from pandas import read_csv, to_numeric
from numpy import where, nan

def printLine():
    print('-----------------------------------------------------------------------------------------------------------------')

titanicDf = read_csv('titanic.csv')
print(titanicDf.sample(10))
print('Shape = {0}'.format(titanicDf.shape))
printLine()

nullDf = titanicDf.isnull().sum().reset_index()
print(nullDf)
printLine()

uniqueNum = titanicDf['number'].unique().tolist()
print('Unique Number = {0}'.format(uniqueNum))

#Convert argument to a numeric type
titanicDf['number_numeric_only'] = to_numeric(arg=titanicDf['number'], errors='coerce')
#Return elements chosen from x or y depending on condition.
titanicDf['number_categorical_only'] = where(titanicDf['number_numeric_only'].isnull(),titanicDf['number'], nan)

uniqueNum = titanicDf['number_numeric_only'].unique().tolist()
print('Unique Number = {0}'.format(uniqueNum))
printLine()

titanicDf['cabin_digit'] = titanicDf['Cabin'].str.extract(pat='(\\d+)')  #To extract digit from 'Cabin'  using regular expression 
titanicDf['cabin_char'] = titanicDf['Cabin'].str.extract(pat='([A-Z])') #To extract alphabets  from 'Cabin' using regular expression

print(titanicDf.sample(10))
titanicDf.to_csv('titanic_clean_data.csv' ,index=False)

