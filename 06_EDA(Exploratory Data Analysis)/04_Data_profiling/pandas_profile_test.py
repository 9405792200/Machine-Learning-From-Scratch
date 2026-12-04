from pandas import read_csv
from data_profiling import ProfileReport

titanicDf = read_csv("train.csv")
profileRep = ProfileReport(df=titanicDf, title="Data Profiling Report")
profileRep.to_file('titanic.html')