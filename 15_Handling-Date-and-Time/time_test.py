from pandas import read_csv, to_datetime
from datetime import datetime

def printLine():
    print('--------------------------------------------------------------------------------------------------------------')
    
messageDf = read_csv('messages.csv') 
print(messageDf.sample(10))
printLine()  

messageDf.info() 
printLine()

messageDf['date'] = to_datetime(messageDf['date'])
messageDf.info() 
printLine()

# .dt is a datetime accessor for pandas Series with datetime data
#Time Components:->
messageDf['time_part'] = messageDf['date'].dt.time  #To get time part from DateTime
messageDf['hour'] = messageDf['date'].dt.hour       #hour: Returns the hour component (0-23).
messageDf['minute'] = messageDf['date'].dt.minute   #minute: Returns the minute component (0-59).
messageDf['second'] = messageDf['date'].dt.second   #second: Returns the second component (0-59).
messageDf['microsecond'] = messageDf['date'].dt.microsecond #microsecond: Returns the microsecond component (0-999999).

#Date Components:->
messageDf['date_part'] = messageDf['date'].dt.date   #To get date part from DateTime
messageDf['date_year'] = messageDf['date'].dt.year   #To access The year of the datetime
messageDf['date_month'] = messageDf['date'].dt.month #To access The month of the datetime (1-12)
messageDf['date_month_name'] = messageDf['date'].dt.month_name() #To access The month name
messageDf['date_day'] = messageDf['date'].dt.day     #To access The day of the month.
messageDf['date_day_name'] = messageDf['date'].dt.day_name()     #To access The day name.
messageDf['date_dayofweek'] = messageDf['date'].dt.dayofweek # dayofweek or .weekday: To access The day of the week (0 for Monday, 6 for Sunday).
messageDf['date_dayofyear'] = messageDf['date'].dt.dayofyear #To accrss The day of the year (1-366).
messageDf['date_quarter'] = messageDf['date'].dt.quarter     #To access The quarter of the year.

#.is_month_start, .is_month_end, .is_quarter_start, .is_quarter_end, .is_year_start, .is_year_end: Boolean indicators for start/end of periods.
messageDf['is_month_start'] = messageDf['date'].dt.is_month_start
messageDf['is_month_end'] = messageDf['date'].dt.is_month_end
messageDf['is_quarter_start'] = messageDf['date'].dt.is_quarter_start
messageDf['is_quarter_end'] = messageDf['date'].dt.is_quarter_end
messageDf['is_year_start'] = messageDf['date'].dt.is_year_start
messageDf['is_year_end'] = messageDf['date'].dt.is_year_end

todayDate = datetime.now()
print('Today Date = {0}'.format(todayDate))
printLine()

dayDiff = (todayDate - messageDf['date'])
messageDf['msg_age_days'] = dayDiff.dt.days


print(messageDf.sample(10))
printLine()

messageDf.to_csv('messages_datetime.csv',index=False)