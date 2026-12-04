import pandas as pd 

#To read json file into dataframe
trainData = pd.read_json("train.json")
print(trainData)
print('-'*130)
urlData = pd.read_json("https://api.exchangerate-api.com/v4/latest/INR")
print(urlData)