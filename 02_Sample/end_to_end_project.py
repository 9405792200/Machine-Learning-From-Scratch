import pandas as pd 
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

placementData = pd.read_excel("placement.xlsx")

sns.scatterplot(x='cgpa' , y ='iq' , data=placementData, hue = 'placed')
plt.show()

X = placementData[['cgpa', 'iq']]
Y = placementData['placed']

X_train,X_test,Y_train,Y_test = train_test_split( X,  Y, test_size = 0.2)

model = LogisticRegression()
model.fit(X_train, Y_train)
Y_prediction = model.predict(X_test)

print(f'Score of model = {model.score(X_test, Y_test)}')



