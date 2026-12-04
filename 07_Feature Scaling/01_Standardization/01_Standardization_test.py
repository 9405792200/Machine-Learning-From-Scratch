import pandas as pd 
import matplotlib.pyplot as plt
import seaborn as sns

socNetDf = pd.read_csv('Social_Network_Ads.csv')
print(socNetDf.sample(5))
print("---------------------------------------------------------------------")

#In this task I want to scale value of Age & EstimatedSalary column
meanAge = socNetDf['Age'].mean()
stdAge =  socNetDf['Age'].std() 
print("Age Mean = {0} Age Standard Deviation = {1}".format(meanAge, stdAge))
print("---------------------------------------------------------------------")
meanSalary = socNetDf['EstimatedSalary'].mean()
stdSalry = socNetDf['EstimatedSalary'].std()
print("Salary Mean = {0} Salary Standard Deviation = {1}".format(meanSalary, stdSalry))
print("---------------------------------------------------------------------")

#Formula for Standardizaiton scaling X' = (X_input - X_mean)/X_standard_Deviation
scaleAge = (socNetDf['Age'] - meanAge)/stdAge
scaleSalary = (socNetDf['EstimatedSalary'] - meanSalary)/stdSalry

#To add scale value as new column to master dataframe 
socNetDf['ScaleAge'] = scaleAge;
socNetDf['ScaleSalary'] = scaleSalary;

#After Standardize scaling mean should be Zero(0) and Standard Deviation should be one (1)
#describe() display result in scientific notation, if we want in generic (plain) notation
pd.set_option('display.float_format', '{:.2f}'.format)
print(socNetDf.describe())
print("---------------------------------------------------------------------")

#Just to maintain scale values in csv file 
socNetDf.to_csv("Social_Network_Ads_scale.csv", index=False)

#To represent shape of data is remain same after scaling
plt.subplot(1,2,1)
sns.scatterplot(data = socNetDf, x = 'EstimatedSalary', y = 'Age', hue = 'Purchased')
plt.title('Original Salary vs Age')
plt.subplot(1,2,2)
sns.scatterplot(data = socNetDf, x = 'ScaleSalary', y = 'ScaleAge', hue = 'Purchased')
plt.title('Scaled Salary vs Age')
plt.show()

plt.subplot(1,2,1)
sns.kdeplot(data = socNetDf, x = 'Age', fill=True, hue = 'Purchased')
plt.title('Original Data')
plt.subplot(1,2,2)
plt.title('Scaled Data')
sns.kdeplot(data = socNetDf, x = 'ScaleAge', fill=True, hue = 'Purchased')
plt.show()

plt.subplot(1,2,1)
sns.kdeplot(data = socNetDf, x = 'EstimatedSalary', fill=True, hue = 'Purchased')
plt.title('Original Data')
plt.subplot(1,2,2)
sns.kdeplot(data = socNetDf, x = 'ScaleSalary', fill=True, hue = 'Purchased')
plt.title('Scaled Data')
plt.show()