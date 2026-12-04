from pandas import read_csv
from seaborn import scatterplot
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering

def printLine():
    print('-------------------------------------------------------------')
    
aggHerClsDf = read_csv('agglomerative_sample_data.csv')
print(aggHerClsDf.sample(10))
printLine()

scatterplot(data=aggHerClsDf, x='feature_1', y='feature_2')
plt.show()

X = aggHerClsDf[['feature_1','feature_2']]

#To create linkage there are different method of linkage 'single, complete, average, weighted, centroid, median, ward'
Z = linkage(y=X, method='ward', metric='euclidean') 
dendrogram(Z) #Plot the hierarchical clustering as a dendrogram
plt.title('Hierarchical Clustering Dendrogram')
plt.xlabel('Sample index')
plt.ylabel('Distance')
plt.show()

#Agglomerative Clustering with available linkage method 'ward','complete','average','single'
aggClus = AgglomerativeClustering(n_clusters=3, linkage='ward') 
aggClus.fit(X)

print('Feature Names = {}'.format(aggClus.feature_names_in_.tolist()))
aggHerClsDf['cluster'] = aggClus.labels_
aggHerClsDf.to_csv('agglomerative_output.csv',index=False)

scatterplot(data=aggHerClsDf, x='feature_1', y='feature_2', hue='cluster')
plt.show()