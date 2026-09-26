import pandas as pd
from sklearn.model_selection import GridSearchCV
from models.base_models import create_logistic_regression_pipeline, get_temporal_cv_splits

def find_best_c_parameter(X_train: pd.DataFrame, y_train: pd.Series):
    pipeline = create_logistic_regression_pipeline()
    param_grid = {'model__C': [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]}

    custom_cv = get_temporal_cv_splits(X_train, n_splits=5)

    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring='average_precision',
        cv=custom_cv, 
        n_jobs=-1,
        verbose=3
    )

    grid_search.fit(X_train, y_train)

    return grid_search.best_estimator_