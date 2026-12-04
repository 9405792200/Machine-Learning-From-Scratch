import pandas as pd 
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

dataSetNames = sns.get_dataset_names()
print(dataSetNames)

tipsDf = sns.load_dataset('tips')
print(tipsDf.sample(5))

# ----------------- scatterplot (Numeric Vs Numeric) ---------------------
sns.scatterplot(data = tipsDf, x = 'tip', y = 'total_bill', hue = 'sex')
plt.show()

titanicDf = pd.read_csv('train.csv')
print(titanicDf.sample(5))

#------------------- barplot (Categorical Vs Numeric) -------------------------------
plt.subplot(1,2,1)
sns.barplot(data = titanicDf, x = 'Survived', y = 'Age', errorbar = None)
plt.subplot(1,2,2)
sns.barplot(data = titanicDf, x = 'Survived', y = 'Age', hue = 'Sex',errorbar = None)
plt.show()

plt.subplot(1,2,1)
sns.barplot(data = titanicDf, x = 'Pclass', y = 'Age', errorbar = None)
plt.subplot(1,2,2)
sns.barplot(data = titanicDf, x = 'Pclass', y = 'Age', hue = 'Sex',errorbar = None)
plt.show()

plt.subplot(1,2,1)
sns.barplot(data = titanicDf, x = 'Pclass', y = 'Fare', errorbar = None)

plt.subplot(1,2,2)
sns.barplot(data = titanicDf, x = 'Pclass', y = 'Fare', hue = 'Survived',errorbar = None)
plt.show()
#---------- boxplot() -----------------------------------
plt.subplot(1,2,1)
sns.boxplot(data = titanicDf, x = 'Sex', y = 'Age')

plt.subplot(1,2,2)
sns.boxplot(data = titanicDf, x = 'Pclass', y = 'Age', hue = 'Sex')
plt.show()

plt.subplot(1,2,1)
sns.boxplot(data = titanicDf, x = 'Survived', y = 'Age')

plt.subplot(1,2,2)
sns.boxplot(data = titanicDf, x = 'Survived', y = 'Age', hue = 'Sex')
plt.show()

plt.subplot(1,3,1)
sns.kdeplot(data = titanicDf, x = 'Age', fill = True, hue = 'Survived')

plt.subplot(1,3,2)
sns.kdeplot(data = titanicDf, x = 'Pclass', fill = True, hue = 'Survived')

plt.subplot(1,3,3)
sns.kdeplot(data = titanicDf, x = 'Fare', fill = True, hue = 'Survived')
plt.show()
#---------------------------------------------------------------------

#------------------- heatmap (Categorical Vs Categorical) -------------------------------
statSurvivedPclass = pd.crosstab(titanicDf['Survived'],titanicDf['Pclass'])
sns.heatmap(statSurvivedPclass,annot=True, fmt=".1f")
plt.show()

statSibSpSurvived = pd.crosstab(titanicDf['SibSp'], titanicDf['Survived'])
sns.heatmap(statSibSpSurvived, annot = True, fmt = '0.1f')
plt.show()

sns.pairplot(titanicDf, hue = 'Survived')
plt.show()