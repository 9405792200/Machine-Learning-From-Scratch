from pandas import read_csv
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.preprocessing import LabelEncoder
from dtreeviz import model
from os import rename
import matplotlib.pyplot as plt
                         
def printLine():
    print('-------------------------------------------------------------------------------------------------')

irisDf = read_csv('iris.csv')
shape = irisDf.shape
print('shape of Dataframe = {}'.format(shape))
printLine()
print('Sample of Dataframe :->')
print(irisDf.sample(10))
printLine()

lblObj = LabelEncoder()
irisDf['target'] = lblObj.fit_transform(irisDf['target'])

YcolName = 'target'
XcolName = irisDf.columns.tolist()
XcolName.remove(YcolName)
print('XcolName = {}'.format(XcolName))
print('YcolName = {}'.format(YcolName))
printLine()

decTreeModel = DecisionTreeClassifier(criterion='entropy')
decTreeModel.fit(irisDf[XcolName], irisDf[YcolName])
print('Classes in DataFrame = {}'.format(decTreeModel.classes_)) #classes_ return target classes
print('Feature names in = {}'.format(decTreeModel.feature_names_in_.tolist())) #feature_names_in_  return input feature name used during model training
print('Feature importances = {}'.format(decTreeModel.feature_importances_.tolist())) #feature_importances_ return importances of feature
print('Depth of Decision Tree = {}'.format(decTreeModel.get_depth())) #Return the depth of the decision tree.
print('No.of Leaves of the decision tree = {}'.format(decTreeModel.get_n_leaves()))#Return the number of leaves of the decision tree.
printLine()

#Plot tree
plot_tree(decision_tree=decTreeModel, feature_names=decTreeModel.feature_names_in_, class_names=lblObj.classes_)
plt.show()

#Initializing dtreeviz.model --- dtreeviz for Decision tree visualization
vizModel = model( decTreeModel, irisDf[XcolName], irisDf[YcolName], 
                  feature_names=decTreeModel.feature_names_in_.tolist(), 
                  class_names=lblObj.classes_.tolist()
                 )
vizModView = vizModel.view()
try:
    vizModView.save('decision_tree') 
#.svg stands for Scalable Vector Graphics — it's a file format used to display graphics, like images or diagrams, using XML-based vector data.
except Exception as e:    
    rename('decision_tree','decision_tree.html') 