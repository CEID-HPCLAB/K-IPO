from cmath import tau

import pandas as pd; import numpy as np
from copy import deepcopy
from time import perf_counter as time

from collections.abc import Callable
from typing import Union

from scipy.stats import beta, binom

from kipo.importance import compute_importance, kendall_tau, topk_ordering, topk_mag, topk_overlap
from kipo.generator import generate_data_pool
from kipo.utils import BudgetExhausted

class KIPOSelector:
    
    def __init__(self, num_features: int, tau_threshold: float = 0.7, feature_importance = None,
                 topk_ordering: int = None, topk_overlap: int = None, magnitude_threshold: float = None, max_block_size = None, 
                 min_block_size = None, max_dry_attempts: int = 25, score: Union[str, Callable] = "ANOVA", 
                 max_pools: int = None, max_evals: int = None, fut_alpha: float = None, fut_win: int = None, **imp_args):
        
        self.num_features = num_features; self.feature_importance = feature_importance; 
        self.max_block_size = max_block_size; self.min_block_size = min_block_size; self.magnitude_threshold = magnitude_threshold
        self.imp_args = imp_args; self.max_dry_attempts = max_dry_attempts; self.score = score

        if not (0 < tau_threshold <= 1):
            raise ValueError("[ERROR] Invalid value for parameter tau_threshold. Expected a float in (0, 1]")

        if fut_alpha is not None:
            if not (0 < fut_alpha < 1):
                raise ValueError("[ERROR] Invalid value for parameter fut_alpha. Expected a float in (0, 1)")
            
            if max_evals is None:
                raise ValueError("[ERROR] Parameter fut_alpha requires max_evals to be set")
        
        if fut_win is not None and (int(fut_win) != fut_win or fut_win < 1):
            raise ValueError("[ERROR] Invalid value for parameter fut_win. Expected a positive integer")

        self.fut_alpha = fut_alpha; self.fut_win = fut_win
        self.max_pools = max_pools; self.max_evals = max_evals
        
        self.tau_threshold = tau_threshold

        self.topk_ordering = self._parse_topk(topk_ordering, "topk_ordering"); self.topk_overlap = self._parse_topk(topk_overlap, "topk_overlap")

        self.nominal_cols = None

    
    def _accept(self, chunk, X_train, y_train):
        aug_imp = compute_importance(score = self.score, X_train = pd.concat([X_train, chunk], ignore_index = True),
                                    y_train = pd.concat([y_train, pd.DataFrame({y_train.columns[0]: [1] * chunk.shape[0]})], ignore_index = True).to_numpy().ravel(), 
                                    nominal_cols = self.nominal_cols, **self.imp_args)
        
        tau = kendall_tau(self.feature_importance, aug_imp)
        
        if np.isnan(tau) or tau < self.tau_threshold:
            return False
        
        if self.topk_overlap is not None and not topk_overlap(self.feature_importance, aug_imp, self.topk_overlap):
            return False
        
        if self.topk_ordering is not None and not topk_ordering(self.feature_importance, aug_imp, self.topk_ordering):
            return False

        if (self.topk_ordering is not None and self.magnitude_threshold is not None and
            (np.any(topk_mag(self.feature_importance, aug_imp, self.topk_ordering) > self.magnitude_threshold) or np.any(topk_mag(self.feature_importance, aug_imp, self.topk_ordering) < 2 - self.magnitude_threshold))
        ):  
            return False
        
        return True


    def check_fut(self, total_needed_samples, evals_left):
        out = self._outcomes[-self.fut_win:] if self.fut_win is not None else self._outcomes

        if total_needed_samples == 0:
            self._finish_prob = 1.0; return

        k = -(-int(total_needed_samples) // max(1, min(int(self.max_block_size), int(total_needed_samples))))

        if evals_left < k:
            self._finish_prob = 0.0

            raise BudgetExhausted(f"[ERROR] Not enough evaluations left to complete augmentation (needed: {k}, left: {evals_left}). Stopping augmentation")

        self._p_upper = 1.0 if int(sum(out)) >= len(out) else float(beta.ppf(1 - self.fut_alpha, int(sum(out)) + 1, len(out) - int(sum(out))))

        self._finish_prob = float(binom.sf(k - 1, int(evals_left), self._p_upper))

        if self._finish_prob < self.fut_alpha:
            raise BudgetExhausted(f"[ERROR] Futility check failed. Stopping augmentation")

    
    def select(self, X_train, y_train, X_test = None, y_test = None, ratio = 1, generator = "smotenc", nominal_cols = None, preprocessing = None, pool = None, **gen_args):
        if nominal_cols is not None:
            self.nominal_cols = [X_train.columns.get_loc(c) for c in nominal_cols]

        if pool is not None:
            pos = 0
        
        if self.feature_importance is None:
            self.feature_importance = compute_importance(score = self.score,
                                                        X_train = pd.concat([X_train, X_test] if X_test is not None else [X_train], axis = 0), 
                                                        y_train = pd.concat([y_train, y_test] if y_test is not None else [y_train], axis = 0).values.ravel(), 
                                                        X_test = X_test if X_test is not None else None, y_test = y_test.values.ravel() if y_test is not None else None, 
                                                        nominal_cols = self.nominal_cols,
                                                        **self.imp_args)
                                           
        major = int((y_train == 0).sum().iloc[0]); minor = int((y_train == 1).sum().iloc[0])
        total_needed_samples = max(0, int(major * ratio) - minor); requested_samples = total_needed_samples

        num_pools = 0; num_evals = 0; generated_samples = 0
        
        self.max_block_size = min(max(total_needed_samples // 4, 2500) if self.max_block_size is None else self.max_block_size, total_needed_samples)
        self.min_block_size =  min(int(total_needed_samples * 0.05), 50) if self.min_block_size is None else self.min_block_size

        trace = []; self._outcomes = []; self._finish_prob = np.nan; self._p_upper = np.nan

        if pool is not None and not isinstance(pool, pd.DataFrame):
            pool = pd.DataFrame(pool, columns = X_train.columns)

        seed_generator = np.random.default_rng(int(time())); gen_args.setdefault("random_state", seed_generator.integers(0, 2**31 - 1).item())

        print(f"[INFO] total number of requested samples: {total_needed_samples}, generator: {generator}, \
                importance mode: {getattr(self.score, '__name__', self.score)}, max block size: {self.max_block_size}, min block size: {self.min_block_size}")

        extra = [f"kendall's tau threshold: {self.tau_threshold}"]

        if getattr(self, "topk_overlap", None) is not None:
            extra.append(f"topk overlap: {self.topk_overlap}")
        
        if getattr(self, "topk_ordering", None) is not None:
            extra.append(f"topk ordering: {self.topk_ordering}")

        print("[INFO]", ", ".join(extra), flush = True)

        state = "completed"

        try:
            while total_needed_samples > 0:

                if self.max_pools is not None and num_pools >= self.max_pools:
                    raise BudgetExhausted(f"[ERROR] Maximum number of data pools ({self.max_pools}) reached. Stopping augmentation")

                if self.max_evals is not None and num_evals >= self.max_evals:
                    raise BudgetExhausted(f"[ERROR] Maximum number of evaluations ({self.max_evals}) reached. Stopping augmentation")
                
                current_seed = seed_generator.integers(0, 2**31 - 1); gen_args["random_state"] = int(current_seed)
                
                block_size = min(self.max_block_size, total_needed_samples); self.min_block_size = min(self.min_block_size, block_size)

                if pool is not None:
                    data_pool = pool.iloc[pos:pos + block_size]; pos += data_pool.shape[0]
                    if data_pool.shape[0]  == 0:
                        raise BudgetExhausted(f"[ERROR] No more samples left in the provided pool. Stopping augmentation")
                else:
                    data_pool = generate_data_pool(generator, X_train, y_train, block_size, **gen_args)

                data_pool.reset_index(drop = True, inplace = True)

                num_pools += 1; generated_samples += data_pool.shape[0]

                if self.fut_alpha is not None:
                    self.check_fut(total_needed_samples, self.max_evals - num_evals)

                num_evals += 1

                if self._accept(data_pool, X_train, y_train):
                    total_needed_samples -= data_pool.shape[0]; X_train = pd.concat([X_train, data_pool], ignore_index = True)
                    y_train = pd.concat([y_train, pd.DataFrame({y_train.columns[0]: [1] * data_pool.shape[0]})], ignore_index = True)

                    self._outcomes.append(True); trace.append(requested_samples - total_needed_samples)
                
                    continue

                self._outcomes.append(False); trace.append(requested_samples - total_needed_samples)        
            
                i = 1;  dry_attempts = 0
                
                while (data_pool.shape[0] // 2**i >= self.min_block_size):
                
                    chunk_size = data_pool.shape[0] // 2**i
                    drop_idxs = []; accepted_any = False

                    for start_idx in range(0, data_pool.shape[0], chunk_size):
                        end_idx = min(start_idx + chunk_size, data_pool.shape[0]); chunk = data_pool.iloc[start_idx: end_idx]

                        if chunk.shape[0] < self.min_block_size:
                            break

                        if self.max_evals is not None and num_evals >= self.max_evals:
                            raise BudgetExhausted(f"[ERROR] Maximum number of evaluations ({self.max_evals}) reached. Stopping augmentation")

                        if self.fut_alpha is not None:
                            self.check_fut(total_needed_samples, self.max_evals - num_evals)
                        
                        num_evals += 1
                        
                        if self._accept(chunk, X_train, y_train):
                            total_needed_samples -= chunk.shape[0]; X_train = pd.concat([X_train, chunk], ignore_index = True)
                            y_train = pd.concat([y_train, pd.DataFrame({y_train.columns[0]: [1] * chunk.shape[0]})], ignore_index = True)
                            
                            drop_idxs.extend(range(start_idx, end_idx)); accepted_any = True; dry_attempts = 0

                            self._outcomes.append(True); trace.append(requested_samples - total_needed_samples)
                        
                        else:
                            self._outcomes.append(False); trace.append(requested_samples - total_needed_samples)

                            dry_attempts += 1
                            if dry_attempts >= self.max_dry_attempts:
                                break
                    
                    if dry_attempts >= self.max_dry_attempts:
                        break  
                                
                    if not accepted_any:
                        pass
                    
                    else:
                        data_pool = data_pool.drop(drop_idxs); data_pool.reset_index(drop = True, inplace = True)
                    
                    i += 1
        
        except BudgetExhausted as e:
            state = str(e)
                    
        aug_imp = compute_importance(score = self.score, X_train = X_train, y_train = y_train.values.ravel(), X_test = X_test if X_test is not None else None, 
                                     y_test = y_test.values.ravel() if y_test is not None else None, nominal_cols = self.nominal_cols, **self.imp_args)   
        
        info = {
            "generator": generator,
            "requested_samples": requested_samples,
            "kendall_tau_threshold": self.tau_threshold,
            "achieved_kendall_tau": kendall_tau(self.feature_importance, aug_imp),
            "topk_ordering": self.topk_ordering,
            "topk_overlap": self.topk_overlap,
            "minority_class_samples_before": minor,
            "minority_class_samples_after": int((y_train == 1).sum().iloc[0]),
            "majority_class_samples": major,
            "max_block_size": self.max_block_size,
            "min_block_size": self.min_block_size,
            "state": state, 
            "completed": state == "completed",
            "added": requested_samples - total_needed_samples,
            "completion_share": (requested_samples - total_needed_samples) / requested_samples if requested_samples > 0 else 1.0,
            "max_pools": self.max_pools,
            "max_evaluations": self.max_evals, 
            "generated_pools": num_pools,
            "evaluations": num_evals,
            "trace": trace,
            "futility_alpha": self.fut_alpha,
            "futility_window": self.fut_win,
            "accepted_rows": int((y_train == 1).sum().iloc[0]) - minor,
            "candidate_acceptance_rate": (int((y_train == 1).sum().iloc[0]) - minor) / generated_samples if generated_samples > 0 else 1.0

        }

        return X_train, y_train, info
    

    def _parse_topk(self, value, name):
        if value is None or value == 0:
            return None

        if isinstance(value, float) and 0 <= value <= 1:
            k = round(value * self.num_features)
            
            if k >= 1:
                return k

        if isinstance(value, (int, float)) and value >= 1 and float(value).is_integer():
            k = int(value)
            
            if k <= self.num_features:
                return k
                
        raise ValueError(f"[ERROR] Invalid value for parameter {name}. Expected an integer in [1, {self.num_features}] or a float in [0, 1]")