from pandas import read_csv
from sklearn.cluster import DBSCAN
from seaborn import scatterplot
import matplotlib.pyplot as plt

def printLine():
    print('-----------------------------------------------------------')

df = read_csv('sample_data.csv')
print(df.sample(10))
printLine()

X = df[['feature_1','feature_2']]

#DBSCAN - Density-Based Spatial Clustering of Applications with Noise. 
#Finds core samples of high density and expands clusters from them. 
#This algorithm is particularly good for data which contains clusters of similar density and can find clusters of arbitrary shape.
dbscanObj = DBSCAN(eps=0.5, min_samples=10)
dbscanObj.fit(X)

df['label'] = dbscanObj.labels_

scatterplot(data=df, x='feature_1', y='feature_2', hue='label',palette='tab10')
plt.show()

df.to_csv('dbscan_result.csv', index=False)