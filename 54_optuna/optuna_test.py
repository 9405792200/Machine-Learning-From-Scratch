from pandas import read_csv
import optuna
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score

def objective(trial):
    #Here provide trial set for parameters 
    n_est = trial.suggest_int(name='n_estimators', low=1, high=1000, step=1, log=True)
    criterion = trial.suggest_categorical(name='criterion', choices=['gini', 'entropy', 'log_loss'])
    max_features = trial.suggest_categorical(name='max_features', choices=['sqrt', 'log2', None])
    class_weight = trial.suggest_categorical(name='class_weight', choices=['balanced', 'balanced_subsample', None])
    bootstrap = trial.suggest_categorical(name='bootstrap', choices=[True])
    
    #Read dataset & split feature & target    
    heartDf = read_csv('heart.csv')
    target = 'target'
    feature = heartDf.columns.tolist()
    feature.remove(target)
    X = heartDf[feature] #input feature
    y = heartDf[target]  #target 
    
    model = RandomForestClassifier(n_estimators=n_est, 
                                   criterion=criterion, 
                                   max_features=max_features, 
                                   class_weight=class_weight, 
                                   bootstrap=bootstrap,
                                   random_state=42)
    score = cross_val_score(estimator=model, X=X, y=y, cv=10).mean()
    return score #Return score for optuna to maximize
    

study = optuna.create_study(direction="maximize") #create_study into maximize direction
study.optimize(func=objective, n_trials=50, show_progress_bar=True) # call objective function & Run 50 trial to find the best parameters
print('------------------------------------------------------------------------------------------------------------------------------------')
print('Best Parameter = {}'.format(study.best_params))  #To get best parameter 

#To plot study
disp = optuna.visualization.plot_optimization_history(study)
disp.show()