from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

def create_logistic_regression_pipeline(random_seed: int = 1):

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            penalty="l2",
            class_weight="balanced", 
            max_iter=2000, 
            solver="lbfgs",
            random_state=random_seed,
            n_jobs=-1
        ))
    ])

    return pipeline

