import pandas as pd 
import matplotlib.pyplot as plt 
import seaborn as sns

titanicDf = pd.read_csv("train.csv")

#------------------------- count plot ---------------------------------
plt.subplot(2,4,1)
sns.countplot(data = titanicDf, x = 'Survived', hue = 'Survived')
plt.subplot(2,4,2)
sns.countplot(data = titanicDf, x = 'Pclass', hue = 'Pclass')
plt.subplot(2,4,3)
sns.countplot(data = titanicDf, x = 'Sex', hue = 'Sex')
plt.subplot(2,4,4)
sns.countplot(data = titanicDf, x = 'Embarked', hue = 'Embarked')
plt.subplot(2,4,5)

#----------------------- pie chart ---------------------------------------
titanicDf['Survived'].value_counts().plot(kind = 'pie', autopct='%1.1f%%')
plt.subplot(2,4,6)
titanicDf['Pclass'].value_counts().plot(kind = 'pie', autopct='%1.1f%%')
plt.subplot(2,4,7)
titanicDf['Sex'].value_counts().plot(kind = 'pie', autopct='%1.1f%%')
plt.subplot(2,4,8)
titanicDf['Embarked'].value_counts().plot(kind = 'pie', autopct='%0.2f')
plt.show()

#--------------------- histplot --------------------------------------------
plt.subplot(1,2,1)
sns.histplot(data = titanicDf, x = 'Age', bins = 10)
plt.subplot(1,2,2)
sns.histplot(data = titanicDf, x = 'Fare', bins = 10)
plt.show()
#---------------------- displot -------------------------------------------------
sns.displot(data = titanicDf, x = 'Age')
plt.show()
sns.displot(data = titanicDf, x = 'Fare')
plt.show()
#---------------------- boxplot --------------------------------------------------
plt.subplot(1,2,1)
sns.boxplot(data = titanicDf, y = 'Age')

plt.subplot(1,2,2)
sns.boxplot(data = titanicDf, y = 'Fare')

plt.show()