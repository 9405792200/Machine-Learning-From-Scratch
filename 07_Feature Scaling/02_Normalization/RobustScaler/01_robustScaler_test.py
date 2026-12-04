from pandas import read_csv
import matplotlib.pyplot as plt
import seaborn as sns

socNetDf = read_csv('Social_Network_Ads.csv')
print(socNetDf.sample(5))
print("--------------------------------------------------------------------------------------")

#Formula for Robust scaling X' = (X_input - X_median)/IQR

#In this task I want to scale value of Age & EstimatedSalary column
ageMedian = socNetDf['Age'].median()#To calculate median value of age   
Q1 = socNetDf['Age'].quantile(0.25) #25th percentile value of age 
Q3 = socNetDf['Age'].quantile(0.75) #75th percentile value of age  
AgeIQR = Q3 - Q1
print("Median Age = {0} IQR Age = {1}".format(ageMedian, AgeIQR))
print("--------------------------------------------------------------------------------------")

salaryMedian = socNetDf['EstimatedSalary'].median() #To calculate median value of Salary
Q1 = socNetDf['EstimatedSalary'].quantile(0.25) #25th percentile value of salary
Q3 = socNetDf['EstimatedSalary'].quantile(0.27) #75th percentile value of salary
SalIQR = Q3 - Q1
print("Median Salary = {0} IQR Salary = {1}".format(salaryMedian, SalIQR))
print("--------------------------------------------------------------------------------------")

socNetDf['AgeScale'] = (socNetDf['Age'] - ageMedian) / AgeIQR
socNetDf['SalaryScale'] = (socNetDf['EstimatedSalary'] - salaryMedian) / SalIQR

print(socNetDf.describe())
print("--------------------------------------------------------------------------------------")

#To represent shape of data it is remain same after scaling
plt.subplot(1,2,1)
sns.scatterplot(data = socNetDf, x = 'Age', y = 'EstimatedSalary', hue = 'Purchased')
plt.title('Orignal Data')
plt.subplot(1,2,2)
plt.title('Scale Data')
sns.scatterplot(data = socNetDf, x = 'AgeScale', y = 'SalaryScale', hue = 'Purchased')
plt.show()


plt.subplot(1,2,1)
sns.kdeplot(data = socNetDf, x = 'Age', hue = 'Purchased', fill=True)
plt.title('Origal Age Data')
plt.subplot(1,2,2)
sns.kdeplot(data = socNetDf, x = 'AgeScale', hue = 'Purchased', fill=True)
plt.title('Scale Age Data')
plt.show()

plt.subplot(1,2,1)
sns.kdeplot(data = socNetDf, x = 'EstimatedSalary', hue = 'Purchased', fill=True)
plt.title('Origal Salary Data')
plt.subplot(1,2,2)
sns.kdeplot(data = socNetDf, x = 'SalaryScale', hue = 'Purchased', fill=True)
plt.title('Scale Salary Data')
plt.show()
