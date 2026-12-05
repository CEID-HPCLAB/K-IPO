import logging; import warnings
import os; import yaml; import pandas as pd; import numpy as np

import argparse

from sklearn.model_selection import train_test_split

from scipy.stats import kendalltau

from rich.console import Console

from kipo.selector import KIPOSelector as KIPO
from kipo.utils import load_data, preprocessing, encode_target, extract_target_var
from kipo.models import models
from kipo.importance import compute_importance

import copy

from utils import (compute_explanations, compute_final_results, calculate_threshold, compute_metrics)

import torcpy

logging.getLogger().setLevel(logging.WARNING)
logging.getLogger("smote_variants").setLevel(logging.WARNING)
warnings.filterwarnings("ignore")


def work(index, model_name, kipo_X_train_aug, kipo_X_test_aug, kipo_y_train_aug, 
         kipo_y_test_aug, num_cols, cat_cols, xai_methods):
    
    model_conf = models[model_name]
    estimator = copy.deepcopy(model_conf["model"](**model_conf["params"]))
    try:
        estimator.fit(kipo_X_train_aug, kipo_y_train_aug.values.ravel())

    except np.linalg.LinAlgError:
        return [], None

    probs = estimator.predict_proba(kipo_X_test_aug)[:, -1]
    preds = probs >= calculate_threshold(kipo_y_test_aug, probs, criterion = "geo_mean")

    pred_metrics = compute_metrics(probs, preds, kipo_y_test_aug)

    xai_metrics = compute_explanations(X_train = kipo_X_train_aug, y_train = kipo_y_train_aug.values.ravel(), estimator = estimator,
                                        X_test = kipo_X_test_aug, y_test = kipo_y_test_aug.values.ravel(), num_cols = num_cols, 
                                        cat_cols = cat_cols, mode = xai_methods[index])

    return pred_metrics, xai_metrics


def is_nominal(col):
    if isinstance(col, str):
        return True
    
    if "order" in col:           
        return not col["order"]
    
    opts = next(iter(col.values()))       
    
    return not (opts or {}).get("order") if isinstance(opts, dict) else not opts


def main():

    console = Console() 

    n_workers = torcpy.num_workers()
    
    plural = "" if n_workers == 1 else "s"
    console.print(f"[magenta][INFO] running with {n_workers} torcpy worker{plural}.[/magenta]")

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type = str, default = None, help = "(Raw) Dataset path")
    parser.add_argument("--eval_dataset", type = str, default = None, help = "Evaluation Dataset path")
    parser.add_argument("--xai", type = bool, action = argparse.BooleanOptionalAction, default = True, help = "Specify whether to perform explainability evaluation on the given dataset")

    args = parser.parse_args()

    def load_config():
        with open(os.path.join(os.path.dirname(__file__), "config.yml")) as f:
            return yaml.safe_load(f)

    run_config = load_config()

    DATASET = args.dataset if args.dataset is not None else run_config["dataset"]
    TRAIN_TEST_RATIO = run_config["train_test_ratio"]
    SEED_GEN = run_config["seed"]
    MODELS = run_config["models"]
    XAI_METHODS = run_config["XAI_methods"]

    with open(os.path.join(os.path.dirname(__file__), "..", "datasets", "config", f"{os.path.splitext(DATASET)[0]}.yml")) as f:
        conf = yaml.safe_load(f)

    cat_cols = [list(col.keys())[0] for col in conf.get("cat_cols", [])]; num_cols = conf.get("num_cols", [])
    
    nominal_cols = [col if isinstance(col, str) else next(iter(col)) for col in conf.get("cat_cols") or [] if is_nominal(col)]

    data = load_data(os.path.join(os.path.dirname(__file__), "..", "datasets", "data", DATASET), conf)
    X, y = extract_target_var(data, conf)
    
    y = encode_target(y, conf)

    X_train, X_test, y_train, y_test = train_test_split(X, y, train_size = TRAIN_TEST_RATIO, random_state = SEED_GEN, stratify = y)
            
    X_train = X_train.reset_index(drop = True); X_test = X_test.reset_index(drop = True)
    y_train = y_train.reset_index(drop = True); y_test = y_test.reset_index(drop = True)

    X = pd.concat([X_train, X_test], ignore_index = True)
    y = pd.concat([y_train, y_test], ignore_index = True)
    
    X, _ = preprocessing(X, conf); num_features = X.shape[1]
    
    X_train = X.iloc[:len(X_train)].reset_index(drop = True)
    X_test  = X.iloc[len(X_train):].reset_index(drop = True)

    if nominal_cols:
        nominal_idx = [X_train.columns.get_loc(c) for c in nominal_cols]
    else:
        nominal_idx = None; nominal_cols = None

    raw_imp = compute_importance(score = "f-score_ANOVA", X_train = X, y_train = y.values.ravel(), nominal_cols = nominal_idx)
    
    tasks = []
    
    for i, mod_name in enumerate(MODELS):
        task = torcpy.submit(work, i, mod_name, X_train, X_test, y_train, 
                            y_test, num_cols, cat_cols, XAI_METHODS)
        tasks.append(task)
    
    torcpy.wait()
    
    pred_results = []; xai_results = []

    for task in tasks:
        metrics, xai = task.result()
        pred_results.append(metrics); xai_results.append(xai)

    final_pred_results = compute_final_results(pred_results)

    console = Console() 
    console.print(f"[green][INFO] training and testing of all models completed successfully[/green]")

    metrics_form = " | ".join(f"[bold]{k}[/bold]: [bright_cyan]{v:.4f}[/bright_cyan]" for k, v in final_pred_results.items())
    console.print(f"[green][INFO] predictive capabilities -> [/green] {metrics_form}")

    kendall_tau = []
  
    for xai_res in xai_results:
        rank_a = pd.Series(range(1, len(xai_res) + 1), index = xai_res.values)
        
        rank_b = raw_imp.rank(ascending = False)
        
        common = rank_a.index.intersection(rank_b.index)
        
        kendall_tau.append(kendalltau(rank_a[common], rank_b[common]).statistic)

    avg_tau = round(np.nanmean(kendall_tau), 4)

    tau_form = " | ".join(f"[bold]{m}[/bold]: [bright_cyan]{t:.4f}[/bright_cyan]"
                          for m, t in zip(["shap", "sofi", "gaminet"], kendall_tau))

    console.print(f"[dark_orange][INFO] kendall's tau ->[/dark_orange] {tau_form}")
    console.print(f"[dark_orange][INFO] average kendall's tau ->[/dark_orange] [white]{avg_tau:.4f}[/white]")


if __name__ == "__main__":
    torcpy.start(main)