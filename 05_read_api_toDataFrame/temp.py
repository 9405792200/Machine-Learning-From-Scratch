import pandas as pd 

movieDf = pd.read_csv("tmdbData.csv")

print(movieDf.duplicated().sum())

movieDf.drop_duplicates(inplace = True)

print(movieDf)