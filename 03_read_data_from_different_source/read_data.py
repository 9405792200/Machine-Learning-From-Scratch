import requests
import pandas as pd
from io import StringIO

#To read data from URL
url =r'https://raw.githubusercontent.com/cs109/2014_data/master/countries.csv'
urlData = requests.get(url)
#In Python, StringIO is a module from the io library that allows you to use a string buffer (in-memory string) as a file-like object. 
#It's useful when you want to simulate file operations (like reading/writing) on strings instead of actual files
fileData = StringIO(urlData.text)
df = pd.read_csv(fileData)
print(df)
print("---------------------------------------------------------")

#To read data from tab separated file 
print('Data from tab separated file:->')
tabDf = pd.read_csv("movie_titles_metadata.tsv", sep="\t",names=['Sr.No','Movie Name','Release Year','Rating','Votes','Type'])
print(tabDf)
print("---------------------------------------------------------")

#To set column names, as first row of file
print('Data from csv file:->') 
data = pd.read_csv('test.csv', header = 1)
print(data)
print("---------------------------------------------------------")

#To read data of different encoder
print('Data from csv with encoding latin file:->') 
zomatoDf = pd.read_csv("zomato.csv",encoding = 'latin_1')
print(zomatoDf)
print("---------------------------------------------------------")

#To convert datatypes in read_csv() use dtype
print('Data from csv with target column type int:->')
trainDf = pd.read_csv("aug_train.csv",dtype={'target':int})
print(trainDf)
print("----------------------------------------------------------")

#To Handle dates use parse_dates parameter to parse column into Date, to replace full name with short name use converters
count = 0
def replaceTeamName(fullName):  
    global count
    shortName = ''
    if fullName == 'Royal Challengers Bangalore':
        shortName = 'RCB'
    elif fullName == 'Kings XI Punjab':   
        shortName = 'KXIP'
    elif fullName == 'Delhi Daredevils':  
        shortName = 'DD'
    elif fullName == 'Mumbai Indians':
        shortName = 'MI'
    elif fullName == 'Chennai Super Kings':  
        shortName = 'CSK'
    elif fullName == 'Deccan Chargers':
        shortName = 'DC'
    elif fullName == 'Delhi Capitals':
        shortName = 'DCA'
    elif fullName == 'Gujarat Lions':
        shortName = 'GL'
    elif fullName == 'Kochi Tuskers Kerala':
        shortName == 'KTK'
    elif fullName == 'Kolkata Knight Riders': 
        shortName = 'KKR'
    elif fullName == 'Pune Warriors':
        shortName = 'PW'
    elif fullName == 'Rajasthan Royals':
        shortName = 'RR'
    elif fullName == 'Rising Pune Supergiant':
        shortName = 'RPS'
    elif fullName == 'Rising Pune Supergiants':  
        shortName = 'RPS'
    elif fullName == 'Sunrisers Hyderabad':
        shortName = 'SH' 
    count =  count + 1        
    return shortName
    
iplDf = pd.read_csv("IPL Matches 2008-2020.csv", converters = {'team1': replaceTeamName, 'team2':replaceTeamName},parse_dates = ['date'])
print(iplDf[['team1','team2']])
print("Replace Function Call Count={0}".format(count))
print("--------------------------------------------------------------------------------")
#To read data in chunks, we use chunksize parameter
ipldfs = pd.read_csv("IPL Matches 2008-2020.csv", chunksize=200)
totalCount = 0
for eachdf in ipldfs:
    rowColCount = eachdf.shape
    totalCount = totalCount + rowColCount[0] #To get row count
    print(rowColCount)
print("Total Row Count = {0}".format(totalCount))    