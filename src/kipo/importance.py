from sklearn.feature_selection import f_classif; from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier; from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier; from xgboost import XGBClassifier 

from catboost import CatBoostClassifier; from lightgbm import LGBMClassifier

import inspect

import numpy as np
np.int = int

from piml.models import GAMINetClassifier
from piml import Experiment

import contextlib; import io

from scipy.stats import kendalltau, f
from scipy import optimize
from scipy.special import betaln
    
import pandas as pd; import numpy as np

import shap
import torch

from .sofi import SOFI_Explainer


use_gpu = torch.cuda.is_available()
    

def compute_bgshap_dataset(X, size = None):
    if size == None or size >= X.shape[0]:
        return X
    try:
        return pd.DataFrame(shap.kmeans(X, size))
    
    except Exception:
        return pd.DataFrame(shap.sample(X, size))
    

def shap_explainer(est, data):
    match est:
        case DecisionTreeClassifier() | RandomForestClassifier():
            return shap.TreeExplainer(est, feature_perturbation = "tree_path_dependent") 
        
        case XGBClassifier() | CatBoostClassifier() | LGBMClassifier():
            if use_gpu:
                return shap.GPUTreeExplainer(est, feature_perturbation = "tree_path_dependent")
            else:
                return shap.TreeExplainer(est, feature_perturbation = "tree_path_dependent")
        
        case LogisticRegression():
            data = np.array(data)
            return shap.LinearExplainer(est, masker = shap.maskers.Independent(data)) 
            
        case _ if isinstance(est, MLPClassifier):
            return shap.KernelExplainer(est.predict_proba, data)
        
        case _:
            return shap.Explainer(est, data)
        
        
def kendall_tau(a: pd.Series, b: pd.Series):
    common = a.index.intersection(b.index)
    
    ar = a[common].rank(ascending = False, method = 'average')
    br = b[common].rank(ascending = False, method = 'average')

    tau, _ = kendalltau(ar, br)

    return float(tau)


def topk_mag(a: pd.Series, b: pd.Series, k: int) -> bool:
    k -= 1

    rat_ref = a.values[1:] / a.values[:-1] 
    rat_aug = b.values[1:] / b.values[:-1]

    return np.abs(rat_aug[:k]) / np.abs(rat_ref[:k] + 1e-10)


def topk_ordering(a: pd.Series, b: pd.Series, k: int) -> float:
        return a.index[:k].equals(b.index[:k])


def topk_overlap(a: pd.Series, b: pd.Series, k: int) -> bool:
    top_a = set(a.index[:k]); top_b = set(b.index[:k])
    
    return len(top_a & top_b) == k


def avg_importances(importances):
    importances = pd.concat(importances, axis = 1)
    
    return importances.mean(axis = 1).sort_values(ascending = False)


def _validate_importances(importances, X_train, func_name):
    if not isinstance(importances, pd.Series):
        values = np.asarray(importances).ravel()
        
        if values.size != X_train.shape[1]:
            raise ValueError(f"{func_name!r} returned {values.size} values; expected {X_train.shape[1]}.")
        
        importances = pd.Series(values, index = X_train.columns)

    if set(importances.index) != set(X_train.columns):
        raise ValueError(f"{func_name!r} must return values indexed by X_train columns.")
    
    if not pd.api.types.is_numeric_dtype(importances):
        raise ValueError(f"{func_name!r} must return numeric values.")

    return importances.sort_values(ascending = False)


def corr_ratio_f(level_index, y):
    level_index = np.asarray(level_index, dtype = int).ravel(); y = np.asarray(y, dtype = int).ravel()
    
    n = len(y); p = y.mean() if n else 0.0
    if n < 3 or p <= 0.0 or p >= 1.0:
        return 0.0
    
    n_l = np.bincount(level_index); a_l = np.bincount(level_index, weights = y, minlength = len(n_l))
    m = n_l > 0
    
    eta2 = float((n_l[m] * (a_l[m] / n_l[m] - p) ** 2).sum() / (n * p * (1.0 - p)))
    if eta2 >= 1.0:
        return float(np.finfo(float).max)
    
    return (n - 2) * eta2 / (1.0 - eta2)


def log_f_sf(x, d1, d2):
    if x <= 0:
        return 0.0
    
    v = float(f.logsf(x, d1, d2))
    if np.isfinite(v) and v > -600.0:
        return v
    
    a, b = d2 / 2.0, d1 / 2.0; z = d2 / (d2 + d1 * x)
    
    return float(a * np.log(z) + b * np.log1p(-z) - np.log(a) - betaln(a, b) + np.log(_betacf(a, b, z)))


def _betacf(a, b, x, itmax = 100000, eps = 1e-15):
    tiny = 1e-300; qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny); h = d
    
    for m in range(1, itmax + 1):
        m2 = 2 * m
        
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d; d = 1.0 / (d if abs(d) > tiny else tiny)
        
        c = 1.0 + aa / c; c = c if abs(c) > tiny else tiny; h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        
        d = 1.0 + aa * d; d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c; c = c if abs(c) > tiny else tiny; de = d * c; h *= de
        
        if abs(de - 1.0) < eps:
            break
    
    return h


def p_matched_f1(corr_ratio_f, n_levels, n):
    
    L, n = int(n_levels), int(n)
    
    if L <= 2 or corr_ratio_f <= 0 or n <= L:
        return float(max(corr_ratio_f, 0.0))
    
    eta2 = corr_ratio_f / (corr_ratio_f + n - 2.0)
    FL = (eta2 / (L - 1)) / ((1.0 - eta2) / (n - L))
    
    logp = log_f_sf(FL, L - 1, n - L)
    if logp >= 0.0:
        return 0.0
    
    g = lambda lx: log_f_sf(np.exp(lx), 1, n - 2) - logp
    
    hi = np.log(max(1.0, FL * (L - 1)))
    while g(hi) > 0:
        hi += 1.0
    
    lo = hi - 1.0
    while lo > -60 and g(lo) < 0:
        lo -= 1.0

    return float(np.exp(optimize.brentq(g, lo, hi, xtol = 1e-13, rtol = 1e-13)))


def compute_importance(score, X_train, y_train, X_test = None, y_test = None, nominal_cols = None, estimator = None, **imp_args):
    
    match score.lower() if isinstance(score, str) else score:
        
        case "estimator_feature_importance":
            if isinstance(estimator, XGBClassifier):
                imp = estimator.get_booster().get_score(importance_type = 'gain') 
            
            elif hasattr(estimator, "feature_importances_"):
                imp = estimator.feature_importances_
            
            elif isinstance(estimator, LogisticRegression):
                imp = estimator.coef_.flatten()
            
            elif isinstance(estimator, CatBoostClassifier):
                imp = estimator.get_feature_importance(type = "FeatureImportance")
          
            elif isinstance(estimator, (GAMINetClassifier)):
                exp = Experiment()
                
                est = exp.make_pipeline(
                    model = estimator,
                    train_x = X_train,
                    train_y = y_train.ravel(),
                    test_x = X_test,
                    test_y = y_test.ravel()
                )

                with contextlib.redirect_stdout(io.StringIO()), \
                    contextlib.redirect_stderr(io.StringIO()):
          
                    from IPython.display import clear_output
                    _ = exp.register(est, "piml_model")
                    clear_output(wait = False)

                features_importance = exp.model_interpret(model = "piml_model", show = "global_fi", return_data = True).data

                cols_mapping = [X_test.columns[int(f[1:])] if f.startswith("X") and f[1:].isdigit() else f 
                                for f in features_importance["Feature Name"]]
               
                importances = pd.Series(features_importance["Importance"].values, index = cols_mapping).sort_values(ascending = False)
                
                return importances
                            
            else:
                raise ValueError("Estimator does not provide feature importances.")
            
            importances = pd.Series(imp, index = X_test.columns).sort_values(ascending = False)
            
            return importances
        
        case "f-score_anova" | "anova":
            if nominal_cols is None:
                f_vals = np.nan_to_num(f_classif(X_train, y_train)[0], nan = 0.0, posinf = 0.0, neginf = 0.0)
            
                importances = pd.Series(f_vals, index = X_train.columns).sort_values(ascending = False)

            else:
                X_train_np = np.asarray(X_train, dtype = float); y_train = np.asarray(y_train, dtype = int).ravel()

                nominal_cols = sorted(int(j) for j in nominal_cols)
                
                levels = {j: np.unique(X_train_np[:, j]) for j in nominal_cols}
                cuts = {j: (v[1:] + v[:-1]) / 2.0 for j, v in levels.items()}

                f_vals = np.nan_to_num(f_classif(X_train_np, y_train)[0], nan = 0.0, posinf = 0.0, neginf = 0.0)

                for j in nominal_cols:
                    level_index = np.searchsorted(cuts[j], np.asarray(X_train_np, dtype = float)[:, j], side = "right")
                    f_vals[j] = p_matched_f1(corr_ratio_f(level_index, y_train), np.count_nonzero(np.bincount(level_index)), len(level_index))

            importances = pd.Series(f_vals, index = X_train.columns).sort_values(ascending = False)

            return importances

        case "shap":
            X = compute_bgshap_dataset(X_train, imp_args.get("bg_data_size", 200)); explainer = shap_explainer(estimator, X)
            
            try:
                shap_vals = explainer(X_test).values; features = explainer(X_test).feature_names

            except Exception:
                shap_vals = explainer(X_test, check_additivity = False).values; features = explainer(X_test, check_additivity = False).feature_names

            if shap_vals.ndim == 3:
                shap_vals = shap_vals[:, :, 1]

            importances = pd.Series(np.abs(shap_vals).mean(0), index = features).sort_values(ascending = False)
            
            return importances

        case "sofi":
            sofi = SOFI_Explainer(estimator, X_test, y_test, encoder = None, priors = 'greedy')

            indices, _, _ = sofi.run()
            
            return [X_test.columns[i] for i in indices]

        case _ if callable(score):
            sig = inspect.signature(score)
            
            try:
                sig.bind(X_train, y_train, **imp_args); args = (X_train, y_train)
            
            except TypeError:
                try:
                    sig.bind(X_train, **imp_args); args = (X_train,)
                
                except TypeError as e:
                    raise TypeError(f"{score.__name__!r} must accept (X_train, y_train, **kwargs) or (X_train, **kwargs).") from e
            
            importances = _validate_importances(score(*args, **imp_args), X_train, score.__name__)

            return importances

        case _:
            raise ValueError(f"[ERROR] Unknown importance mode: {getattr(score, '__name__', score)}. Supported modes are: estimator_feature_importance, f-score_ANOVA, shap, sofi.")