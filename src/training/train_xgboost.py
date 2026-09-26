import optuna
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from optuna.samplers import TPESampler 
from models.base_models import create_xgboost_pipeline, get_temporal_cv_splits
from sklearn.model_selection import train_test_split

def find_best_xgboost_parameters(X_train: pd.DataFrame, y_train: pd.Series, n_trials: int = 30):
    custom_cv = get_temporal_cv_splits(X_train, n_splits=5)
    def objective(trial):
        params = {
            'model__n_estimators': trial.suggest_int('model__n_estimators', 100, 1000), 
            'model__max_depth': trial.suggest_int('model__max_depth', 3, 7),
            'model__learning_rate': trial.suggest_float('model__learning_rate', 0.01, 0.3, log=True),
            'model__subsample': trial.suggest_float('model__subsample', 0.5, 1.0),
            'model__colsample_bytree': trial.suggest_float('model__colsample_bytree', 0.5, 1.0)
        }
        
        scores = []
        best_iters = [] 
        
        for train_idx, val_idx in custom_cv:

            X_f_train, y_f_train = X_train.iloc[train_idx], y_train.iloc[train_idx]
            
            val_es_idx, val_opt_idx = train_test_split(val_idx, test_size=0.5, shuffle=False)
            
            X_f_val_es, y_f_val_es = X_train.iloc[val_es_idx], y_train.iloc[val_es_idx]
            X_f_val_opt, y_f_val_opt = X_train.iloc[val_opt_idx], y_train.iloc[val_opt_idx]
            
            pos_count = (y_f_train == 1).sum()
            if pos_count == 0: 
                continue
                
            fold_scale_weight = (y_f_train == 0).sum() / pos_count
            
            pipeline = create_xgboost_pipeline(scale_pos_weight=fold_scale_weight, random_seed=1)
            pipeline.set_params(**params)
            
            pipeline.named_steps['model'].set_params(early_stopping_rounds=50)
            
            preprocessor = pipeline[:-1]
            xgb_model = pipeline.named_steps['model']

            X_train_transformed = preprocessor.fit_transform(X_f_train, y_f_train)

            X_val_es_transformed = preprocessor.transform(X_f_val_es)
            X_val_opt_transformed = preprocessor.transform(X_f_val_opt)

            xgb_model.fit(
                X_train_transformed, y_f_train,
                eval_set=[(X_val_es_transformed, y_f_val_es)],
                verbose=False
            )

            fold_proba = xgb_model.predict_proba(X_val_opt_transformed)[:, 1]
            
            if (y_f_val_opt == 1).sum() > 0:
                scores.append(average_precision_score(y_f_val_opt, fold_proba))
            
            best_iters.append(xgb_model.best_iteration)
            
        opt_n_trees = int(np.mean(best_iters)) if best_iters else params['model__n_estimators']
        trial.set_user_attr("optimal_n_estimators", opt_n_trees)
            
        return np.mean(scores) if scores else 0.0

    print("Starting Bayesian optimization (Optuna)")
    sampler = TPESampler(seed=1) 
    study = optuna.create_study(direction='maximize', sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    print(f"\nBest PR-AUC score on validation: {study.best_value:.4f}")
    print(f"Best original hyperparameters: {study.best_params}")

    neg_class_count = (y_train == 0).sum()
    pos_class_count = (y_train == 1).sum()
    scale_weight = neg_class_count / pos_class_count

    best_params_fixed = study.best_params.copy()
    best_params_fixed['model__n_estimators'] = study.best_trial.user_attrs["optimal_n_estimators"]
    
    print(f"Updated number of n_estimators to prevent overfitting: {best_params_fixed['model__n_estimators']}")

    best_pipeline = create_xgboost_pipeline(scale_pos_weight=scale_weight, random_seed=1)
    best_pipeline.set_params(**best_params_fixed)
    
    print("\nTraining the final model on the entire training dataset")
    best_pipeline.fit(X_train, y_train)

    return best_pipeline