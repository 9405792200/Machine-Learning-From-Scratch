import pandas as pd
from seaborn import scatterplot
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans 

def printLine():
    print('-----------------------------------------------------------------------------------------')

studentDf = pd.read_csv('student_clustering.csv')
shapeDf = studentDf.shape
printLine()
print('Shape of DataFrame = {}'.format(shapeDf))
printLine()
print(studentDf.sample(5))
printLine()

scatterplot(data=studentDf, x='cgpa', y='iq')
plt.show()

inertiaList = []
kList = []
for k in range(1,11):
    kmeansObj = KMeans(n_clusters=k)
    kmeansObj.fit(studentDf)    
    kList.append(k)
    inertiaList.append(kmeansObj.inertia_)

plt.plot(kList, inertiaList)
plt.xlabel('K-value')
plt.ylabel('Wcss')
plt.title('Elbow Method')
plt.show()    

kmeansObj = KMeans(n_clusters=4)
kmeansObj.fit(studentDf)
print('cluster_centers = {}'.format(kmeansObj.cluster_centers_.tolist()))
print('Feature Name In = {}'.format(kmeansObj.feature_names_in_))
print('WithIn-cluster sum of squares = {}'.format(kmeansObj.inertia_))
print('Labels = {}'.format(kmeansObj.labels_))
studentDf['label'] = kmeansObj.labels_
printLine()

x_cgpa = kmeansObj.cluster_centers_[:, 0]
y_iq   = kmeansObj.cluster_centers_[:, 1]
scatterplot(data=studentDf, x='cgpa', y='iq', hue='label')
plt.scatter(x_cgpa, y_iq, marker='*',label='Centroid')
plt.legend()
plt.show()

