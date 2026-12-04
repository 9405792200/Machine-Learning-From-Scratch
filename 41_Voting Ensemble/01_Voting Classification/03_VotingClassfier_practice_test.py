from pandas import read_csv
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import accuracy_score

def printLine():
    print('------------------------------------------------------------------------------------')

heartDf = read_csv('heart.csv')
print('DataFrame Sample :->')
print(heartDf.sample(10))
printLine()

yColName = 'target'
xColName = heartDf.columns.tolist()
xColName.remove(yColName)
print('XColName = {}'.format(xColName))
print('YColName = {}'.format(yColName))
printLine()

#--- Divide data into training & testing ---------------
X_train, X_test, Y_train, Y_test = train_test_split(heartDf[xColName], heartDf[yColName], test_size=0.3, random_state=0)

#--------------- Sub estimator will be used in VotingClassifier()
svc1 = SVC(kernel='poly', degree=1, probability=True)
svc2 = SVC(kernel='poly', degree=2, probability=True)
svc3 = SVC(kernel='poly', degree=3, probability=True)
svc4 = SVC(kernel='poly', degree=4, probability=True)
svc5 = SVC(kernel='poly', degree=5, probability=True)

estimators = [('svc1',svc1),('svc2',svc2),('svc3',svc3),('svc4',svc4),('svc5',svc5)]

votingClsModel = VotingClassifier(estimators=estimators, voting='soft')
votingClsModel.fit(X_train, Y_train)
print('VotingClassifier() classes in DataFrame = {}'.format(votingClsModel.classes_))
print('VotingClassifier() feature_names_in = {}'.format(votingClsModel.feature_names_in_.tolist()))
print('VotingClassifier() sub estimator = {}'.format(votingClsModel.estimators_))
print('VotingClassifier() Named estimator = {}'.format(votingClsModel.named_estimators_))
printLine()
#---------------------- Performace metrics -----------------------------
for estimator in votingClsModel.estimators_:
    subEstimatorPred = estimator.predict(X_test)
    score = accuracy_score(y_true=Y_test, y_pred=subEstimatorPred)
    print('{} Model Score = {}'.format(estimator, score))
printLine()
    
y_prediction = votingClsModel.predict(X_test)
modelScore = accuracy_score(y_true=Y_test, y_pred=y_prediction)
print('VotingClassifier() Model Final Score = {}'.format(modelScore))
printLine()
