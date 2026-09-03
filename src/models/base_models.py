from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
import numpy as np
from sklearn.model_selection import TimeSeriesSplit

class DropColumnsTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, cols_to_drop=None):
        self.cols_to_drop = cols_to_drop or ["time_stamp", "txId"]
        
    def fit(self, X, y=None):
        self.is_fitted_ = True 
        return self
        
    def transform(self, X):
        return X.drop(columns=self.cols_to_drop, errors="ignore")

def create_logistic_regression_pipeline(random_seed: int = 1):
    pipeline = Pipeline([
        ("dropper", DropColumnsTransformer()),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            penalty="l2",
            class_weight="balanced", 
            max_iter=2000, 
            solver="lbfgs",
            random_state=random_seed,
            n_jobs=1
        ))
    ])
    return pipeline

def create_xgboost_pipeline(scale_pos_weight: float, random_seed: int = 1):
    pipeline = Pipeline([
        ("dropper", DropColumnsTransformer()),
        ("model", XGBClassifier(
            scale_pos_weight=scale_pos_weight, 
            eval_metric="aucpr", 
            random_state=random_seed, 
            n_jobs=-1
        ))
    ])
    return pipeline

def get_temporal_cv_splits(X, n_splits=5):
    times = np.sort(X['time_stamp'].unique())
    tscv = TimeSeriesSplit(n_splits=n_splits)
    
    splits = []
    for train_t_idx, val_t_idx in tscv.split(times):
        train_times = times[train_t_idx]
        val_times = times[val_t_idx]
        
        train_idx = np.where(X['time_stamp'].isin(train_times))[0]
        val_idx = np.where(X['time_stamp'].isin(val_times))[0]
        
        if len(train_idx) > 0 and len(val_idx) > 0:
            splits.append((train_idx, val_idx))
            
    return splits