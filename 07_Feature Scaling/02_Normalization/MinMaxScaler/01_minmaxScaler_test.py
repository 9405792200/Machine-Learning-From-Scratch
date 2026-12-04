import pandas as pd 
import matplotlib.pyplot as plt 
import seaborn as sns

socMedDf = pd.read_csv('Social_Network_Ads.csv')
print(socMedDf.sample(5))
print("-----------------------------------------------------------------------------")

#In this task I want to scale value of Age & EstimatedSalary column 
minAge = socMedDf['Age'].min()
maxAge = socMedDf['Age'].max()
print("Min Age={0} Max Age={1}".format(minAge, maxAge))
print("-----------------------------------------------------------------------------")

minSalary = socMedDf['EstimatedSalary'].min()
maxSalary = socMedDf['EstimatedSalary'].max()
print("Min Salary={0} Max Salary={1}".format(minSalary, maxSalary))
print("-----------------------------------------------------------------------------")

#Formula for MinMax scaling X' = (X_input - X_min)/(X_max - X_min)
minMaxScaleAge = (socMedDf['Age'] - minAge)/(maxAge - minAge)
socMedDf['minMaxScaleAge'] = minMaxScaleAge

minMaxScaleSalary = (socMedDf['EstimatedSalary'] - minSalary)/(maxSalary - minSalary)
socMedDf['minMaxScaleSalary'] = minMaxScaleSalary

#After MinMax scaling feature scale in range [0, 1]
print(socMedDf.describe())
print("-----------------------------------------------------------------------------")

#Just to maintain scale values in csv file
socMedDf.to_csv('Social_Network_Ads_minMaxScale.csv', index = False)

#To represent shape of data is remain same after scaling
plt.subplot(1,2,1)
plt.title('Orignal Data')
sns.scatterplot(data = socMedDf, x = 'EstimatedSalary', y = 'Age', hue = 'Purchased')
plt.subplot(1,2,2)
plt.title('Scale Data')
sns.scatterplot(data = socMedDf, x = 'minMaxScaleSalary', y = 'minMaxScaleAge', hue = 'Purchased')
plt.show()

plt.subplot(1,2,1)
plt.title('Orignal Data Age ')
sns.kdeplot(data = socMedDf, x = 'Age', hue = 'Purchased', fill=True)
plt.subplot(1,2,2)
plt.title('Scale Data Age')
sns.kdeplot(data = socMedDf, x = 'minMaxScaleAge', hue = 'Purchased', fill=True)
plt.show()

plt.subplot(1,2,1)
plt.title('Orignal Data Salary ')
sns.kdeplot(data = socMedDf, x = 'EstimatedSalary', hue = 'Purchased', fill=True)
plt.subplot(1,2,2)
plt.title('Scale Data Salary')
sns.kdeplot(data = socMedDf, x = 'minMaxScaleSalary', hue = 'Purchased', fill=True)
plt.show()