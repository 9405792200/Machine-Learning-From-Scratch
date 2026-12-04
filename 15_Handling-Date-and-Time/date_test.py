from pandas import read_csv, to_datetime
from datetime import datetime

def printLine():
    print('----------------------------------------------------------------------------------------------------------')

orderDf = read_csv('orders.csv')
print(orderDf.sample(10))
printLine()

orderDf.info()
printLine()

orderDf['date'] = to_datetime(orderDf['date']) #Convert argument to datetime
orderDf.info()
printLine()

# .dt is a datetime accessor for pandas Series with datetime data
#Date Components:->
orderDf['date_year'] = orderDf['date'].dt.year   #To access The year of the datetime
orderDf['date_month'] = orderDf['date'].dt.month #To access The month of the datetime (1-12)
orderDf['date_month_name'] = orderDf['date'].dt.month_name() #To access The month name
orderDf['date_day'] = orderDf['date'].dt.day     #To access The day of the month.
orderDf['date_day_name'] = orderDf['date'].dt.day_name()     #To access The day name.
orderDf['date_dayofweek'] = orderDf['date'].dt.dayofweek # dayofweek or .weekday: To access The day of the week (0 for Monday, 6 for Sunday).
orderDf['date_dayofyear'] = orderDf['date'].dt.dayofyear #To accrss The day of the year (1-366).
orderDf['date_quarter'] = orderDf['date'].dt.quarter     #To access The quarter of the year.

#.is_month_start, .is_month_end, .is_quarter_start, .is_quarter_end, .is_year_start, .is_year_end: Boolean indicators for start/end of periods.
orderDf['is_month_start'] = orderDf['date'].dt.is_month_start
orderDf['is_month_end'] = orderDf['date'].dt.is_month_end
orderDf['is_quarter_start'] = orderDf['date'].dt.is_quarter_start
orderDf['is_quarter_end'] = orderDf['date'].dt.is_quarter_end
orderDf['is_year_start'] = orderDf['date'].dt.is_year_start
orderDf['is_year_end'] = orderDf['date'].dt.is_year_end

todayDate = datetime.today() #To get today's date
print('Today''s Date : {0}'.format(todayDate))
printLine()

diff = todayDate - orderDf['date'] # Date arithmatic 
diffInDays = diff.dt.days # Date difference in days 

orderDf['order_age_days'] = diffInDays

print(orderDf.sample(10))
printLine()

orderDf.to_csv('orders_datetime.csv',index=False)