from pandas import read_csv
from numpy import where 
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from seaborn import kdeplot, boxplot
import matplotlib.pyplot as plt

def printLine():
    print('----------------------------------------------------------------------------------------------------------------')

def plotGraph(data):
    plt.subplot(1,2,1)
    skewCgpa =  data['cgpa'].skew()
    kdeplot(data = data, x = 'cgpa', fill=True)
    plt.title('cgpa skew = {0}'.format(skewCgpa))
    
    plt.subplot(1,2,2)
    skew =  data['placement_exam_marks'].skew()
    kdeplot(data = data, x = 'placement_exam_marks', fill=True)
    plt.title('placement_exam_marks skew = {0}'.format(skew))
    plt.show()
    
    plt.subplot(1,2,1)    
    boxplot(data = data, y = 'cgpa')
       
    plt.subplot(1,2,2)    
    boxplot(data = data, y = 'placement_exam_marks')    
    plt.show()

def calculateZscore(data):
    mean_cgpa = data['cgpa'].mean()
    std_cgpa  = data['cgpa'].std()
    data['cgpa_zscore'] = (data['cgpa'] - mean_cgpa) / std_cgpa #To calculate zscore for 'cgpa'
    startCgpaPoint = mean_cgpa - (3 * std_cgpa)
    endCgpaPoint   = mean_cgpa + (3 * std_cgpa)
    
    mean_placement_exam_marks = data['placement_exam_marks'].mean()
    std_placement_exam_marks  = data['placement_exam_marks'].std()
    data['placement_exam_marks_zscore'] = (data['placement_exam_marks'] - mean_placement_exam_marks) / std_placement_exam_marks #To calculate zscore for 'std_placement_exam_marks'
    start_placement_exam_marks = mean_placement_exam_marks - (3 * std_placement_exam_marks)
    end_placement_exam_marks = mean_placement_exam_marks + (3 * std_placement_exam_marks)
    
    data['cgpa_outlier'] = where((data['cgpa_zscore'] > 3) | (data['cgpa_zscore'] < -3 ), 'Yes','No') #use numpy where condtion 
    data['placement_exam_marks_outlier'] = where((data['placement_exam_marks_zscore'] > 3) | (data['placement_exam_marks_zscore'] < -3 ), 'Yes','No') #use numpy where condtion 
    
    return data,startCgpaPoint,endCgpaPoint, start_placement_exam_marks, end_placement_exam_marks

def modelScore(data):
    X = data[['cgpa','placement_exam_marks']]
    Y = data['placed']
    
    scoreList = cross_val_score(estimator=LogisticRegression(), X=X, y=Y, cv=15)
    print('LogisticRegression() Model Score = {0}'.format(sum(scoreList)/len(scoreList)*100))

placementDf = read_csv('placement.csv')
print('Shape of DataFrame = {0}'.format(placementDf.shape))
printLine()
print(placementDf.sample(10))
printLine()

print('Null Data Information :->')
nullDfInfo = placementDf.isnull().sum().reset_index()
print(nullDfInfo)
printLine()

plotGraph(data=placementDf)
print('Model Score On Orignal Data :->')
modelScore(data=placementDf)
printLine()

print('Calculate zscore is in progress ....')
placementDf,minCgpa, maxCgpa, minExamMark, maxExamMark = calculateZscore(data=placementDf)
printLine()

#Capping outlier It with min & max value
placementDf['cgpa'] = where(placementDf['cgpa'] < minCgpa, minCgpa, placementDf['cgpa'])
placementDf['cgpa'] = where(placementDf['cgpa'] > maxCgpa, maxCgpa, placementDf['cgpa'])

placementDf['placement_exam_marks'] = where(placementDf['placement_exam_marks'] < minExamMark, minExamMark, placementDf['placement_exam_marks'])
placementDf['placement_exam_marks'] = where(placementDf['placement_exam_marks'] > maxExamMark, maxExamMark, placementDf['placement_exam_marks'])

plotGraph(data=placementDf)
print('Model Score On After Caping Outlier Data :->')
modelScore(data=placementDf)
printLine()

#Remove Outlier data after detection 
placementCleanDf = placementDf[(placementDf['cgpa_outlier'] == 'No') & (placementDf['placement_exam_marks_outlier'] == 'No')] #To remove outlier
print('Shape of DataFrame = {0}'.format(placementCleanDf.shape))
printLine()
plotGraph(data=placementCleanDf)
print('Model Score On After Removing Outlier Data :->')
modelScore(data=placementCleanDf)
printLine()

print(placementDf.sample(10))
printLine()

placementDf.to_csv('placement_outlier.csv',index=False)