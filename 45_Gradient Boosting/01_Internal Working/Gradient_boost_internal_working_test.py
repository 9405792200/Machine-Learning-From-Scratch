from pandas import read_csv
from sklearn.tree import DecisionTreeRegressor

def printLine():
    print('------------------------------------------------------')

homepriceDf = read_csv('homeprices.csv')

XcolName = homepriceDf.columns.tolist()
XcolName.remove('price')
print('XColName = {}'.format(XcolName))

n_estimator = 10#number of decision tree
#Step 1 Find mean
homepriceDf['mean'] = homepriceDf['price'].mean()
prediction = homepriceDf['price'].mean()
  
for index in range(n_estimator):     
#step 2 Find residual error
    residual = homepriceDf['price'] - prediction
#step 3 Fit DecisionTreeRegressor() with data & residual error & predict error         
    decTreeModel = DecisionTreeRegressor(max_depth=index+1)
    decTreeModel.fit(homepriceDf[XcolName], residual)    
    pred_residual = decTreeModel.predict(homepriceDf[XcolName])    
# Step 4: Update predictions
    prediction = prediction + pred_residual
    homepriceDf[f'error_{index}'] = pred_residual
    homepriceDf[f'pred_{index}'] = prediction
    
homepriceDf.to_csv('final_homeprices.csv', index=False)
print(homepriceDf.sample(10))