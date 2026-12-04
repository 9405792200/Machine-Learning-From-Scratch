import requests
import pandas as pd 

url = r'https://api.themoviedb.org/3/movie/top_rated?api_key=8265bd1679663a7ea12ac168da84d2e8&language=en-US&page=1'

response = requests.get(url,verify=False) # To get data from URL(API)
resultData = response.json()['results'] #To convert incomming data to json format & then select data for key 'results'
totalPage = response.json()['total_pages']
print("Total Pages = {0}".format(totalPage))
resultDf = pd.DataFrame(resultData)[['id','title','overview','release_date','popularity','vote_average','vote_count','original_title']]

genURL = r'https://api.themoviedb.org/3/movie/top_rated?api_key=8265bd1679663a7ea12ac168da84d2e8&language=en-US&page={0}'
for pageIndex in range(2, totalPage + 1):   
    print("Index = {0}".format(pageIndex))
    response = requests.get(genURL.format(pageIndex),verify=False)
    result = response.json()['results']
    movieDf = pd.DataFrame(result)[['id','title','overview','release_date','popularity','vote_average','vote_count','original_title']]
    resultDf = pd.concat([resultDf, movieDf])
    
print(resultDf.shape) 
print(resultDf)
resultDf.to_csv('tmdbData.csv' ,index = False)    
