from pandas import read_csv
import optuna
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.svm import SVC
from sklearn.ensemble import GradientBoostingClassifier

def objective(trial):
    #Read dataset & split feature & target    
    heartDf = read_csv('heart.csv')
    target = 'target'
    feature = heartDf.columns.tolist()
    feature.remove(target)
    X = heartDf[feature] #input feature
    y = heartDf[target]  #target 
    
    estimator = trial.suggest_categorical(name='estimator', choices=['svc', 'RandomForestClassifier', 'GradientBoostingClassifier'])    
    
    if estimator == 'RandomForestClassifier':
        #Here provide trial set for parameters 
        n_est = trial.suggest_int(name='n_estimators', low=1, high=1000, step=1, log=False)
        criterion = trial.suggest_categorical(name='criterion', choices=['gini', 'entropy', 'log_loss'])
        max_features = trial.suggest_categorical(name='max_features', choices=['sqrt', 'log2', None])
        class_weight = trial.suggest_categorical(name='class_weight', choices=['balanced', 'balanced_subsample', None])
        bootstrap = trial.suggest_categorical(name='bootstrap', choices=[True])        
        model = RandomForestClassifier(n_estimators=n_est, 
                                       criterion=criterion, 
                                       max_features=max_features, 
                                       class_weight=class_weight, 
                                       bootstrap=bootstrap,
                                       random_state=42)
    elif estimator == 'svc':
        #Here provide trial set for parameters 
        c = trial.suggest_float(name='c', low=1, high=1000, step=1, log=False)
        kernel = trial.suggest_categorical(name='kernel', choices=['linear', 'rbf', 'sigmoid'])
        degree = trial.suggest_int(name='degree', low=1, high=3, step=1, log=True)
        gamma = trial.suggest_categorical(name='gamma', choices=['scale', 'auto'])
        svc_class_weight = trial.suggest_categorical(name='svc_class_weight', choices=['balanced', None])
        model = SVC(C=c, 
                    kernel=kernel, 
                    degree=degree, 
                    gamma=gamma, 
                    class_weight=svc_class_weight,
                    random_state=42)
    else:
        loss = trial.suggest_categorical(name='loss', choices=['log_loss', 'exponential'])
        learning_rate = trial.suggest_float(name='learning_rate', low=0.01, high=1)
        gn_est = trial.suggest_int(name='gn_est', low=1, high=1000, step=1, log=False)
        gcriterion = trial.suggest_categorical(name='gcriterion', choices=['friedman_mse', 'squared_error'])
        max_depth = trial.suggest_int(name='max_depth', low=1, high=10, step=1, log=True)
        model = GradientBoostingClassifier(loss=loss, 
                                           learning_rate=learning_rate,
                                           n_estimators=gn_est,
                                           criterion=gcriterion,
                                           max_depth=max_depth,
                                           random_state=42)        
    
    score = cross_val_score(estimator=model, X=X, y=y, cv=5).mean()
    return score #Return score for optuna to maximize
    

study = optuna.create_study(direction="maximize") #create_study into maximize direction. valid value maximize, minimize
study.optimize(func=objective, n_trials=50, show_progress_bar=True) # call objective function & Run 50 trial to find the best parameters
print('Best Parameter = {}'.format(study.best_params))  #To get best parameter 

#To plot study
disp = optuna.visualization.plot_optimization_history(study)
disp.show()