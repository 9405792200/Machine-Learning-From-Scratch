from pandas import read_csv
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from seaborn import scatterplot

def printLine():
    print('-------------------------------------------------------------------------------')

df = read_csv('sample_data.csv')
print(df.sample(10))
printLine()

X = df[['feature_1','feature_2']]

index = []
inertia = []
for num in range(1, 10):
    kmeansObj = KMeans(n_clusters=num)
    kmeansObj.fit(X)
    index.append(num)
    inertia.append(kmeansObj.inertia_)

print('Index = {}'.format(index))
print('Inertia = {}'.format(inertia))
printLine()

plt.plot(index, inertia)
plt.xlabel('Cluster count')
plt.ylabel('Inertia')
plt.show()

kmeansObj = KMeans(n_clusters=3)
kmeansObj.fit(X)

feature_1 = kmeansObj.cluster_centers_[:, 0]
feature_2   = kmeansObj.cluster_centers_[:, 1]

df['kmeans_result'] = kmeansObj.labels_
scatterplot(data=df, x='feature_1', y='feature_2', hue='kmeans_result')
plt.scatter(feature_1, feature_2,  marker='*',label='Centroid')
plt.legend()
plt.show()

df.to_csv('result.csv', index=False)