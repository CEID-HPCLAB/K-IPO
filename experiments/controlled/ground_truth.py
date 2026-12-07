import os

import numpy as np
import pandas as pd

from utils import FEATURES, OUT, ground_truth

SETTINGS = [("minority_specific", 0.01), ("xor", 0.01), ("xor", 0.05), ("categorical", 0.01), ("rare_subgroup", 0.05)]


if __name__ == "__main__":
    rows = []

    for mech, prev in SETTINGS:
        v = ground_truth(mech, prev)
        order = [j for j in np.argsort(-v, kind = "stable") if v[j] > 0]
        total = v[order].sum()

        for j in order:
            rows.append(dict(scenario = mech, prevalence = prev, feature = FEATURES[j], importance = v[j], share = v[j] / total))

    df = pd.DataFrame(rows).round(2)

    os.makedirs(OUT, exist_ok = True)
    df.to_csv(os.path.join(OUT, "ground_truth.csv"), index = False)

    print(df.to_csv(index = False))