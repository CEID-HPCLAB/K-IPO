<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)"
      srcset="https://ghrb.waren.build/render/banner?header=%21%5Bicon+src%3D%22https%3A%2F%2Fraw.githubusercontent.com%2FCEID-HPCLAB%2FK-IPO%2Fmain%2Flogo%2Fdark.png%22+w%3D%22116%25%22%5D+K-IPO&bg=161B22-21262D&color=E6EDF3&headerfont=Fraunces">
    <source media="(prefers-color-scheme: light)"
      srcset="https://ghrb.waren.build/render/banner?header=%21%5Bicon+src%3D%22https%3A%2F%2Fraw.githubusercontent.com%2FCEID-HPCLAB%2FK-IPO%2Fmain%2Flogo%2Flight.png%22+w%3D%22116%25%22%5D+K-IPO&bg=FFF9F7-FFF0EA&color=1F2328&headerfont=Fraunces">
    <img alt="K-IPO" width="100%"
      src="https://ghrb.waren.build/render/banner?header=%21%5Bicon+src%3D%22https%3A%2F%2Fraw.githubusercontent.com%2FCEID-HPCLAB%2FK-IPO%2Fmain%2Flogo%2Flight.png%22+w%3D%22116%25%22%5D+K-IPO&bg=FFF9F7-FFF0EA&color=1F2328&headerfont=Fraunces">
  </picture>
</p>


# K-IPO: Kendall-constrained Importance Preserving Oversampling for Imbalanced Tabular Data
[![arXiv K-IPO](https://img.shields.io/badge/arXiv-2607.16478-b31b1b.svg)](https://arxiv.org/abs/2607.16478)
[![GitHub release](https://img.shields.io/github/v/release/CEID-HPCLAB/K-IPO?color=%238FD9FB)](https://github.com/CEID-HPCLAB/K-IPO/releases)
[![License](https://img.shields.io/badge/License-Apache--2.0-FFDEAD)](https://www.apache.org/licenses/LICENSE-2.0)  <br>
[![Python 3.10](https://img.shields.io/badge/Python-3.10-purple?logo=python&logoColor=white)](https://www.python.org/downloads/release/python-3100/) 
[![XAI](https://img.shields.io/badge/XAI-Explainable%20AI-228B22)](#)
![Oversampling](https://img.shields.io/badge/Oversampling-001594?style=flat&logo=dna&logoColor=white)

**K-IPO** is a generator-agnostic, *generate-then-select* Python framework for imbalanced tabular data classification that preserves the original feature importance ranking during data augmentation. K-IPO iteratively generates minority-class candidates and accepts them only if their inclusion maintains a user-defined minimum Kendall’s tau ($\tau$) correlation with the reference feature importance ranking. Optionally, stricter constraints can be enforced on the highest-ranked top-k features. Evaluated on 20 imbalanced binary classification datasets using three classifiers and multiple explanation methods, K-IPO achieved the best or tied-best results in feature importance preservation, explanation consistency, and class separability compared with existing oversampling methods, including both conventional and generative approaches. It also generally improved predictive performance while maintaining competitive computational overhead.

> For a detailed description of the K-IPO framework and its experimental evaluation, please refer to our [preprint](https://arxiv.org/abs/2607.16478).

## Table of Contents
- [Prerequisites & Installation](#prerequisites--installation)
- [Usage](#usage)
    - [Demo Example (API)](#demo-example-api)
    - [End-to-End Pipeline for AI4I2020](#end-to-end-pipeline-for-ai4i2020)
- [Datasets](#datasets)
    - [YAML Configuration Files](#yaml-configuration-files)
- [Performance Evaluation](#performance-evaluation)
- [File Structure](#file-structure)
- [Citation](#citation)
- [Acknowledgments](#acknowledgments)

## Prerequisites & Installation

Before installing the project, make sure the following requirements are satisfied:

1. **Python** (**3.10 <= version < 3.11**) is installed on your system (experiments were conducted with Python **3.10.20**).

2. An **MPI** implementation is installed on your system, such as [OpenMPI][open-mpi-link] (recommended) or [MPICH][mpich-link].

> [!WARNING]  
> Make sure that the `mpirun` command is available in your system's `PATH`, as it is required to launch MPI processes.

Clone the repository:
```bash
git clone https://github.com/CEID-HPCLAB/K-IPO.git
cd K-IPO
```

Install the **K-IPO** package and external dependencies:
```bash
# (Recommended) Create and activate a Python virtual environment using Python 3.10
python3.10 -m venv venv
source venv/bin/activate # POSIX (bash/zsh)

chmod +x ./setup.sh
./setup.sh 
```

> [!WARNING] 
> The [PiML](https://selfexplainml.github.io/PiML-Toolbox/_build/html/install.html) toolbox requires `pandas (<2.0.0)`, `numpy (<1.24.0)`, and `scipy (==1.5.3)`. These outdated dependencies conflict with other packages required by K-IPO, and `pip` may fail to automatically resolve the resulting dependency conflicts. To avoid installation issues, a [`setup.sh`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/setup.sh) script is provided to manually install the required dependency versions and configure the K-IPO environment.

## Usage

### Demo Example (API)

The code listing below illustrates a representative example of how K-IPO can be applied to oversample an imbalanced tabular binary classification dataset. `TAU_THRESHOLD`, `TOPK_OVERLAP`, `TOPK_ORDERING`, and `BALANCE_RATIO` are configuration parameters that control the oversampling process. Their values are specified in a [YAML configuration file](https://github.com/CEID-HPCLAB/K-IPO/blob/main/config.yml), which, among other settings, defines the underlying generator used by K-IPO to generate new samples and the dataset on which the oversampling process is performed.

```python
from kipo.selector import KIPOSelector as KIPO

kipo = KIPO(num_features, tau_threshold = TAU_THRESHOLD, topk_ordering = TOPK_ORDERING, 
           topk_overlap = TOPK_OVERLAP)

kipo_X_aug, kipo_y_aug, info = kipo.select(X_train, y_train, X_test, y_test, 
                                           ratio = BALANCE_RATIO, 
                                           generator = gen_conf["method"], 
                                           preprocessing = pipeline, 
                                           **gen_conf["params"])

```

> [!NOTE]
> For a complete example demonstrating the K-IPO synthetic data generation workflow, we refer the reader to the [`example.py`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/example.py) script.

> [!IMPORTANT]
> The K-IPO API does not currently support the direct integration of [TabDDPM](https://github.com/yandex-research/tab-ddpm) as an underlying generator for synthetic sample generation. Unlike the other supported generators (i.e., [CTGAN](https://github.com/sdv-dev/CTGAN), [TVAE](https://github.com/sdv-dev/CTGAN/blob/main/ctgan/synthesizers/tvae.py), [Gaussian Copula](https://docs.sdv.ai/sdv/single-table-data/modeling/synthesizers/gaussiancopulasynthesizer), and [SMOTENC](https://imbalanced-learn.org/stable/references/generated/imblearn.over_sampling.SMOTENC.html)), [TabDDPM](https://github.com/yandex-research/tab-ddpm) does not follow the widely adopted *fit()-sample()* interface. Nevertheless, [TabDDPM](https://github.com/yandex-research/tab-ddpm) can be used as the underlying generator through the driver code provided in [`example.py`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/tab-ddpm/code/example.py) under the [`experiments/tab-ddpm/code`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/tab-ddpm/code) directory. This implementation follows the iterative *generate-then-select* scheme of K-IPO and allows synthetic sample generation under a user-defined Kendall's tau ($\tau$) correlation constraint.

### End-to-End Pipeline for AI4I2020

The [`demo.ipynb`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/demo.ipynb) notebook presents an end-to-end pipeline for augmenting the [AI4I2020](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) predictive maintenance dataset. The pipeline evaluates and compares K-IPO against several state-of-the-art data generation and oversampling methods, including [CTGAN](https://github.com/sdv-dev/CTGAN), [TVAE](https://github.com/sdv-dev/CTGAN/blob/main/ctgan/synthesizers/tvae.py), [Gaussian Copula](https://docs.sdv.dev/sdv/single-table-data/modeling/synthesizers/gaussiancopulasynthesizer) and [SMOTENC](https://imbalanced-learn.org/stable/references/generated/imblearn.over_sampling.SMOTENC.html). 

> [!NOTE]
> Due to its different API, [TabDDPM](https://github.com/yandex-research/tab-ddpm) is not integrated into the end-to-end augmentation pipeline presented in this [notebook](https://github.com/CEID-HPCLAB/K-IPO/blob/main/demo.ipynb). However, using the [`generator.py`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/tab-ddpm/code/generator.py) script and appropriately configuring the `dataset` field in the corresponding [YAML configuration file](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/tab-ddpm/config.yml), the augmented version of the [AI4I2020](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) dataset can still be generated using [TabDDPM](https://github.com/yandex-research/tab-ddpm).

## Datasets

To download and install the datasets used in the manuscript, along with the corresponding `YAML` configuration files, run the following commands:
```bash
chmod +x ./datasets/download.sh
./datasets/download.sh 
```

### YAML Configuration Files

Each dataset is paired with a corresponding `YAML` configuration file that provides K-IPO with the required information to perform the data augmentation process. A representative `YAML` configuration file is structured as follows:

```yaml
# Columns to be dropped before augmentation
drop_cols:
  - column 1
  - column 2

# Target variable configuration
target_col:
  name: name of the target variable
  encoding: True # Set to True if the target variable is already label encoded, False otherwise

# Names of numerical columns
num_cols:
  - column 1
  - column 2

# Names and optional ordering of categorical columns
cat_cols:
  - column 1:
      order: # Specify an order if a hierarchical pattern exists

# CSV separator (default: ',')
sep: ;
```

> [!IMPORTANT]
> The [AI4I2020](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) dataset and its `YAML` configuration file are bundled with the repository under the [`datasets/`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/datasets) folder and can be used directly for the K-IPO [API demonstration](https://github.com/CEID-HPCLAB/K-IPO/blob/main/example.py) and [end-to-end performance evaluation workflow](https://github.com/CEID-HPCLAB/K-IPO/blob/main/demo.ipynb) without any additional setup.

> [!WARNING]
> As discussed earlier, [TabDDPM](https://github.com/yandex-research/tab-ddpm) follows a completely different API design compared to K-IPO and the other generators considered in this work. The main differences are summarized below:
>
> - [TabDDPM](https://github.com/yandex-research/tab-ddpm) assumes that the input data are already prepared, split into training and testing subsets, and serialized into separate `.npy` files corresponding to numerical features, categorical features, and the target variable. Therefore, unlike the other generators, it does not accept a Pandas DataFrame or a NumPy array as input. Instead, it expects the input data to be loaded from predefined file paths.
>
> - The generation of synthetic samples with [TabDDPM](https://github.com/yandex-research/tab-ddpm) requires two additional configuration files: (i) a `TOML` file that defines the parameters of the generation pipeline and (ii) a `JSON` file that describes the schema of the input dataset (e.g., the number of numerical and categorical features).

Consequently, downloading the raw datasets using the commands provided above is not sufficient to run the [TabDDPM](https://github.com/yandex-research/tab-ddpm)-based augmentation workflow. Additional steps are required, including the generation of the corresponding configuration files and the preparation of each dataset in the required `.npy` format. The following commands automate this process:
```bash
# Install the required dependencies and download the corresponding TOML and JSON configuration files
# The TOML files are stored under experiments/tab-ddpm/datasets/config/
# The JSON files are stored in the corresponding dataset directories under K-IPO/experiments/tab-ddpm/datasets/data/
chmod +x ./experiments/tab-ddpm/setup.sh
./experiments/tab-ddpm/setup.sh

# Split each raw dataset into training and testing subsets and store them as .npy files
# in the corresponding dataset directories under experiments/tab-ddpm/datasets/data/
chmod +x ./experiments/tab-ddpm/scripts/split.sh
./experiments/tab-ddpm/scripts/split.sh
```

For a detailed description of the TabDDPM API, please refer to the [official repository](https://github.com/yandex-research/tab-ddpm).

> [!IMPORTANT]
> For the [AI4I2020](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) dataset, the train-test split and the corresponding `.npy` files, along with the two required configuration files ([`TOML`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/tab-ddpm/datasets/config/ai4i2020.toml) and [`JSON`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/tab-ddpm/datasets/data/ai4i2020/info.json)), are already bundled with the repository under the [`experiments/tab-ddpm/datasets/`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/tab-ddpm/datasets) folder. These files can be directly used for [TabDDPM](https://github.com/yandex-research/tab-ddpm)-based augmentation. Use [`example.py`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/tab-ddpm/code/example.py) to generate synthetic samples under a user-defined Kendall's tau ($\tau$) correlation constraint (specified in the [YAML configuration file](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/tab-ddpm/config.yml)), or [`generator.py`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/tab-ddpm/code/generator.py) for unconstrained oversampling. 

## Performance Evaluation

The experimental evaluation presented in the manuscript consists of **three** stages: (a) selecting the most **suitable candidate data generator** to be used as the basis for K-IPO synthetic sample generation, (b) performing a **sensitivity analysis** across the 20 evaluated datasets to determine the optimal K-IPO configuration parameters, namely the Kendall's tau ($\tau$) threshold and the top-k ordering constraint, for each dataset, and (c) evaluating K-IPO against existing data generation and oversampling approaches in terms of **feature importance preservation**, **explanation consistency**, **class separability**, and **predictive performance**.

The results from all three evaluation stages can be reproduced using the [`eval.sh`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/eval.sh) script located in the experiments folder ([`experiments/`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments)), as follows:
```bash
chmod +x ./experiments/eval.sh

# Run the base generator selection stage
./experiments/eval.sh A

# Run the K-IPO sensitivity analysis stage
./experiments/eval.sh B

# Run the K-IPO performance evaluation stage
./experiments/eval.sh C 
```

> [!IMPORTANT] 
> The execution of the above commands requires all 20 raw datasets to be available locally. Therefore, the datasets must be downloaded beforehand using the commands provided in the [Datasets](#datasets) section.


Using the [`heatmap.py`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/heatmap.py)script located in the [`experiments/`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments)folder, you can generate the heatmaps presented in **Figure 3** of the manuscript. To generate the heatmaps, run:
```bash
python ./experiments/heatmap.py 
```

The [`evaluation.ipynb`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/evaluation.ipynb) notebook can be used to generate **Tables 3, 5, 6, 7, 9,** and **10** and **Figure 6** (critical difference diagrams) reported in the manuscript.

> [!NOTE]
> The [`f-score_anova.py`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/f-score_anova.py), [`minority_distribution.py`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/minority_distribution.py), [`perftime_analysis.py`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/perftime_analysis.py), and  [`agreement.py`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/controlled/agreement.py) scripts can be used to generate the Figures 2, 4, 5, and 7 of the manuscript, respectively. 

> [!NOTE]
> The [`fixed_threshold.py`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/fixed_threshold.py), [`ground_truth.py`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/controlled/ground_truth.py), [`comparison.py`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/controlled/comparison.py), [`reference_fidelity.py`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/controlled/reference_fidelity.py), [`agreement.py`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/agreement.py), and [`simulation.py`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/simulation.py) scripts reproduce Tables 3, 9, and 10; Table 12; Tables 13 and 14; Table 15; Table 16; and Table A.18 of the manuscript, respectively.

## File Structure

- [`datasets/`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/datasets): Evaluated datasets (demo: [AI4I2020](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset))
    - [`config/`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/datasets/config): `YAML` configuration files for the datasets
    - [`data/`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/datasets/data): Raw imbalanced datasets
    - [`download.sh`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/datasets/download.sh):  Script for downloading the datasets and their corresponding `YAML` configuration files
- [`experiments/`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments): Experiments folder
    - [`controlled/`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/controlled): Controlled simulations against known feature relevance
        - [`results/`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/controlled/results): Results of the controlled simulations
            - [`comparison/`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/controlled/results/comparison): Comparison of K-IPO with unconstrained oversampling per scenario and seed (in total: 50)
            - [`figures/`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/controlled/results/figures): Figure 7 from the manuscript
                - [`pdf/comparison.pdf`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/controlled/results/figures/pdf/comparison.pdf): .pdf format
                - [`png/comparison.png`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/controlled/results/figures/png/comparison.png): .png format
            - [`comparison.csv`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/controlled/results/comparison.csv): Comparison of K-IPO with unconstrained oversampling for all scenarios, seeds, generators and models
            - [`ground_truth.csv`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/controlled/results/ground_truth.csv): Ground-truth feature relevance per scenario (Table 12 from the manuscript)
            - [`raw.csv`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/controlled/results/raw.csv): Feature importance agreement without oversampling
            - [`reference_fidelity.csv`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/controlled/results/reference_fidelity.csv): Fidelity of the reference importance estimators per scenario and seed
        - [`agreement.py`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/controlled/agreement.py): Generates Figure 7 from the manuscript
        - [`comparison.py`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/controlled/comparison.py): Comparison of K-IPO with unconstrained oversampling (Tables 13 and 14 from the manuscript)
        - [`ground_truth.py`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/controlled/ground_truth.py): Ground-truth feature relevance (Table 12 from the manuscript)
        - [`raw.py`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/controlled/raw.py): Feature importance agreement without oversampling
        - [`reference_fidelity.py`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/controlled/reference_fidelity.py): Fidelity of the reference importance estimators (Table 15 from the manuscript)
        - [`utils.py`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/controlled/utils.py): Helper functions for the controlled simulations
    - [`evaluation/`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/evaluation): Augmented datasets and evaluation results per dataset (in total: 20)
        - [`abalone/`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/evaluation/abalone): Results for abalone dataset
            - [`datasets/`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/evaluation/abalone/datasets): Augmented datasets 
                - [`CTGAN/`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/evaluation/abalone/datasets/CTGAN): Datasets generated with CTGAN (in total: 10)
                - [`GaussianCopula/`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/evaluation/abalone/datasets/GaussianCopula): Datasets generated with GaussianCopula (in total: 10)
                - [`K-IPO/`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/evaluation/abalone/datasets/K-IPO): Datasets generated with K-IPO (in total: 10)
                - [`SMOTENC/`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/evaluation/abalone/datasets/SMOTENC): Datasets generated with SMOTENC (in total: 10)
                - [`TabDDPM/`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/evaluation/abalone/datasets/TabDDPM): Datasets generated with TabDDPM (in total: 10)
                - [`TVAE/`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/evaluation/abalone/datasets/TVAE): Datasets generated with TVAE (in total: 10)
            - [`importance/`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/evaluation/abalone/importance): Feature importance rankings
                - [`CTGAN/`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/evaluation/abalone/importance/CTGAN): Feature importance rankings for datasets generated with CTGAN (in total: 10)
                - [`GaussianCopula/`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/evaluation/abalone/importance/GaussianCopula): Feature importance rankings for datasets generated with GaussianCopula (in total: 10)
                - [`K-IPO/`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/evaluation/abalone/importance/K-IPO): Feature importance rankings for datasets generated with K-IPO (in total: 10)
                - [`SMOTENC/`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/evaluation/abalone/importance/SMOTENC): Feature importance rankings for datasets generated with SMOTENC (in total: 10)
                - [`TabDDPM/`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/evaluation/abalone/importance/TabDDPM): Feature importance rankings for datasets generated with TabDDPM (in total: 10)
                - [`TVAE/`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/evaluation/abalone/importance/TVAE): Feature importance rankings for datasets generated with TVAE (in total: 10)
            - [`results/`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/evaluation/abalone/results): Evaluation results 
                - [`CTGAN.csv`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/evaluation/abalone/results/CTGAN.csv): Detailed results for the 10 CTGAN augmented datasets
                - [`GaussianCopula.csv`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/evaluation/abalone/results/GaussianCopula.csv): Detailed results for the 10 GaussianCopula augmented datasets
                - [`K-IPO.csv`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/evaluation/abalone/results/K-IPO.csv): Detailed results for the 10 K-IPO augmented datasets
                - [`SMOTENC.csv`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/evaluation/abalone/results/SMOTENC.csv): Detailed results for the 10 SMOTENC augmented datasets
                - [`TabDDPM.csv`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/evaluation/abalone/results/TabDDPM.csv): Detailed results for the 10 TabDDPM augmented datasets
                - [`TVAE.csv`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/evaluation/abalone/results/TVAE.csv): Detailed results for the 10 TVAE augmented datasets
        - *(The same pattern is repeated for each of the 20 datasets)*
    - [`external/`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/external): External figures included in the manuscript
        - [`pdf/`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/external/pdf): .pdf format
            - [`f-score_anova.pdf`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/external/pdf/f-score_anova.pdf): Figure 2 from the manuscript
            - [`runtime.pdf`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/external/pdf/runtime.pdf): Figure 4 from the manuscript
        - [`png/`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/external/png): .png format, DPI: 1200
            - [`f-score_anova.png`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/external/png/f-score_anova.png): Figure 2 from the manuscript
            - [`runtime.png`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/external/png/runtime.png): Figure 4 from the manuscript
    - [`fixed_threshold/`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/fixed_threshold): Fixed vs. dataset-specific top-k threshold
        - [`table3.csv`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/fixed_threshold/table3.csv): Table 3 from the manuscript
        - [`table9.csv`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/fixed_threshold/table9.csv): Table 9 from the manuscript
        - [`table10.csv`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/fixed_threshold/table10.csv): Table 10 from the manuscript
    - [`minority_coverage/`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/minority_coverage): Distribution and coverage of the generated minority samples
        - [`figures/`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/minority_coverage/figures): Figure 4 from the manuscript
            - [`minority_distribution.pdf`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/minority_coverage/figures/minority_distribution.pdf): .pdf format
            - [`minority_distribution.png`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/minority_coverage/figures/minority_distribution.png): .png format
        - [`results.csv`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/minority_coverage/results.csv): Distance to closest record, sample types and coverage per dataset, method and run
    - [`nominal_encoding/`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/nominal_encoding): Effect of nominal feature encoding on feature importance
        - [`sensitivity.csv`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/nominal_encoding/sensitivity.csv): Sensitivity of the ANOVA F-scores to the integer coding of nominal features
        - [`simulation.csv`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/nominal_encoding/simulation.csv): Simulation of the importance estimators for nominal features (Table A.18 from the manuscript)
    - [`performance_analysis/`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/performance_analysis): Reported execution times of the evaluated generators for data generation
        - [`abalone/`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/performance_analysis/abalone): Runtime results for abalone dataset
            - [`CTGAN.csv`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/performance_analysis/abalone/CTGAN.csv): Detailed runtime results for CTGAN
            - [`GaussianCopula.csv`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/performance_analysis/abalone/GaussianCopula.csv): Detailed runtime results for GaussianCopula
            - [`K-IPO.csv`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/performance_analysis/abalone/K-IPO.csv): Detailed runtime results for K-IPO
            - [`SMOTENC.csv`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/performance_analysis/abalone/SMOTENC.csv): Detailed runtime results for SMOTENC
            - [`TabDDPM.csv`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/performance_analysis/abalone/TabDDPM.csv): Detailed runtime results for TabDDPM
            - [`TVAE.csv`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/performance_analysis/abalone/TVAE.csv): Detailed runtime results for TVAE
        - *(The same pattern is repeated for each of the 20 datasets)*
    - [`quantitative_comparison/`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/quantitative_comparison): K-IPO search statistics per dataset and backbone generator (acceptance rate, pool generations, total evaluations)
        - [`abalone/`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/quantitative_comparison/abalone): Search statistics for abalone dataset
            - [`CTGAN.csv`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/quantitative_comparison/abalone/CTGAN.csv): Search statistics with CTGAN as backbone generator
        - *(The same pattern is repeated for each of the 20 datasets and for each generator that satisfied the Kendall's $\tau$ threshold)*
    - [`selection/`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/selection): Augmented datasets and evaluation results for selecting the K-IPO backbone generator (in total: 20)
        - [`abalone/`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/selection/abalone): Results for abalone dataset
            - [`datasets/`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/selection/abalone/datasets): Augmented datasets 
                - [`CTGAN/`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/selection/abalone/datasets/CTGAN): Datasets generated with CTGAN (in total: 10)
                - [`GaussianCopula/`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/selection/abalone/datasets/GaussianCopula): Datasets generated with GaussianCopula (in total: 10)
                - [`SMOTENC/`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/selection/abalone/datasets/SMOTENC): Datasets generated with SMOTENC (in total: 10)
                - `TabDDPM/`: Datasets generated with TabDDPM (in total: 10) (for the `abalone` dataset, TabDDPM failed to satisfy the required Kendall's $\tau$ threshold of 0.7)
                - [`TVAE/`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/selection/abalone/datasets/TVAE): Datasets generated with TVAE (in total: 10)
            - [`results/`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/selection/abalone/results): Evaluation results
                - [`CTGAN.csv`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/selection/abalone/results/CTGAN.csv): Detailed results for the ten CTGAN augmented datasets
                - [`GaussianCopula.csv`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/selection/abalone/results/GaussianCopula.csv): Detailed results for the ten GaussianCopula augmented datasets
                - [`SMOTENC.csv`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/selection/abalone/results/SMOTENC.csv): Detailed results for the ten SMOTENC augmented datasets
                - `TabDDPM.csv`: Detailed results for the ten TabDDPM augmented datasets (for the `abalone` dataset, TabDDPM failed to satisfy the required Kendall's $\tau$ threshold of 0.7)
                - [`TVAE.csv`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/selection/abalone/results/TVAE.csv): Detailed results for the ten TVAE augmented datasets
        - *(The same pattern is repeated for each of the 20 datasets)*
    - [`sensitivity_analysis/`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/sensitivity_analysis): Sensitivity analysis of K-IPO on the evaluated datasets
        - [`datasets/`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/sensitivity_analysis/datasets): Augmented datasets 
            - [`abalone/`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/sensitivity_analysis/datasets/abalone): Abalone augmented datasets (in total: 12)
            - *(The same pattern is repeated for each of the 20 datasets)*
        - [`heatmaps/`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/sensitivity_analysis/heatmaps): Heatmaps of generated datasets (Figure 3 from the manuscript)
            - [`pdf/`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/sensitivity_analysis/heatmaps/pdf): Heatmaps of generated datasets (.pdf format)
                - [`abalone.pdf`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/sensitivity_analysis/heatmaps/pdf/abalone.pdf): Heatmap for the abalone dataset (.pdf format)
                - *(The same pattern is repeated for each of the 20 datasets)*
            - [`png/`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/sensitivity_analysis/heatmaps/png): Heatmaps of generated datasets (.png format, DPI: 1200)
                - [`abalone.png`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/sensitivity_analysis/heatmaps/png/abalone.png): Heatmap for the abalone dataset (.png format)
                - *(The same pattern is repeated for each of the 20 datasets)*
        - [`results/`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/sensitivity_analysis/results): Evaluation results from the sensitivity analysis
            - [`abalone.csv`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/sensitivity_analysis/results/abalone.csv): Detailed sensitivity analysis results for the abalone dataset
            - *(The same pattern is repeated for each of the 20 datasets)*
    - [`tab-ddpm/`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/tab-ddpm): [TabDDPM](https://github.com/yandex-research/tab-ddpm) integration
        - [`code/`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/tab-ddpm/code): Core implementation of the [TabDDPM](https://github.com/yandex-research/tab-ddpm)
            - [`lib/`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/tab-ddpm/code/lib): Unmodified from the [official repository](https://github.com/yandex-research/tab-ddpm/tree/main/lib)
            - [`tab_ddpm/`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/tab-ddpm/code/tab_ddpm): Unmodified from the [official repository](https://github.com/yandex-research/tab-ddpm/tree/main/tab_ddpm)
            - [`eval_simple.py`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/tab-ddpm/code/eval_simple.py): Unmodified from the [official repository](https://github.com/yandex-research/tab-ddpm/blob/main/scripts/eval_simple.py)
            - [`example.py`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/tab-ddpm/code/example.py): [TabDDPM](https://github.com/yandex-research/tab-ddpm)-based augmentation with Kendall's tau ($\tau$) constraint
            - [`generator.py`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/tab-ddpm/code/generator.py): [TabDDPM](https://github.com/yandex-research/tab-ddpm) API demonstration
            - [`sample.py`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/tab-ddpm/code/sample.py): Modified version of the original [script](https://github.com/yandex-research/tab-ddpm/blob/main/scripts/sample.py) to support the K-IPO generation workflow
            - [`split.py`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/tab-ddpm/code/split.py): Performs train-test splitting and stores numerical features, categorical features, and the target variable as separate `.npy` files
            - [`split.sh`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/tab-ddpm/code/split.sh): Script for generating the `.npy` files for the 20 evaluated datasets
            - [`train.py`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/tab-ddpm/code/train.py): Unmodified from the [official repository](https://github.com/yandex-research/tab-ddpm/blob/main/scripts/train.py)
            - [`utils_train.py`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/tab-ddpm/code/utils_train.py): Modified version of the original [script](https://github.com/yandex-research/tab-ddpm/blob/main/scripts/utils_train.py) to support the K-IPO generation workflow
        - [`datasets/`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/tab-ddpm/datasets): Raw evaluated datasets following the [TabDDPM](https://github.com/yandex-research/tab-ddpm) data format (demo: [AI4I2020](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset))
            - [`config/`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/tab-ddpm/datasets/config): `TOML` configuration files for the datasets
            - [`data/`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/tab-ddpm/datasets/data): [TabDDPM](https://github.com/yandex-research/tab-ddpm) files for the raw imbalanced datasets
                - [`ai4i2020/`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/tab-ddpm/datasets/data/ai4i2020): [TabDDPM](https://github.com/yandex-research/tab-ddpm) files for the [AI4I2020](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) dataset
                    - [`info.json`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/tab-ddpm/datasets/data/ai4i2020/info.json): Describes the schema of the [AI4I2020](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) dataset
                    - [`X_cat_test.npy`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/tab-ddpm/datasets/data/ai4i2020/X_cat_test.npy): Categorical features of the test split of the [AI4I2020](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) dataset
                    - [`X_cat_train.npy`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/tab-ddpm/datasets/data/ai4i2020/X_cat_train.npy): Categorical features of the train split of the [AI4I2020](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) dataset
                    - [`X_num_test.npy`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/tab-ddpm/datasets/data/ai4i2020/X_num_test.npy): Numerical features of the test split of the [AI4I2020](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) dataset
                    - [`X_num_train.npy`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/tab-ddpm/datasets/data/ai4i2020/X_num_train.npy): Numerical features of the train split of the [AI4I2020](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) dataset
                    - [`y_test.npy`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/tab-ddpm/datasets/data/ai4i2020/y_test.npy): Target variable of the test split of the [AI4I2020](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) dataset
                    - [`y_train.npy`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/experiments/tab-ddpm/datasets/data/ai4i2020/y_train.npy): Target variable of the train split of the [AI4I2020](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) dataset
                - *(The same pattern is repeated for each of the 20 datasets)*
        - [`config.yml`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/tab-ddpm/config.yml): [TabDDPM](https://github.com/yandex-research/tab-ddpm) experiment configuration file
        - [`requirements.txt`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/tab-ddpm/requirements.txt): Additional Python dependencies required for executing the [TabDDPM](https://github.com/yandex-research/tab-ddpm) pipeline
        - [`setup.sh`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/tab-ddpm/setup.sh): Environment setup script for [TabDDPM](https://github.com/yandex-research/tab-ddpm)
    - [`agreement.py`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/agreement.py): Agreement of the benchmark reference rankings with the K-IPO reference (Table 16 from the manuscript)
    - [`config.yml`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/config.yml): Experiments configuration file
    - [`coverage_report.py`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/coverage_report.py): Distance to closest record, sample types and coverage of the generated minority samples
    - [`eval.py`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/eval.py): Evaluation of augmented datasets (both predictive capabilites and top-K overlap)
    - [`eval.sh`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/eval.sh): Script for running the three stages of the experimental evaluation
    - [`eval_raw.py`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/eval_raw.py): Evaluation of the raw (non-augmented) datasets (both predictive capabilites and Kendall's $\tau$)
    - [`evaluation.ipynb`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/evaluation.ipynb): Notebook for generating Tables 5, 6, and 9 and Figure 5 reported in the manuscript
    - [`f-score_anova.py`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/f-score_anova.py): Generates Figure 2 from the manuscript
    - [`fixed_threshold.py`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/fixed_threshold.py): Fixed vs. dataset-specific top-K threshold (Tables 3, 9 and 10 from the manuscript)
    - [`generator.py`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/generator.py): Generation of augmented datasets
    - [`heatmap.py`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/heatmap.py): Generation of heatmaps (Figure 5 from the manuscript)
    - [`imbalance.py`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/imbalance.py): Converts a balanced dataset into an imbalanced one
    - [`ktau_raw.csv`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/ktau_raw.csv): Kendall's $\tau$ of the raw datasets per XAI method (SHAP, SOFI, GAMINet)
    - [`minority_distribution.py`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/minority_distribution.py): Generates Figure 4 from the manuscript
    - [`perftime_analysis.py`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/perftime_analysis.py): Generates Figure 4 from the manuscript
    - [`sensitivity.py`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/sensitivity.py): Sensitivity of the ANOVA F-scores to the integer coding of nominal features
    - [`simulation.py`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/simulation.py): Simulation of the importance estimators for nominal features (Table A.18 from the manuscript)
    - [`topk_features.yml`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/topk_features.yml): Number of top features per dataset (>= 90% cumulative ANOVA F-score)
    - [`topk_features_old.yml`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/topk_features_old.yml): Number of top features per dataset of the original submission
    - [`utils.py`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/experiments/utils.py): Helper functions for running experiments
- [`ground_truth/`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/ground_truth): Ground truth for the evaluated datasets
  -  [`data/`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/ground_truth/data): Feature importance rankings for the evaluated datasets (`<dataset>_old.csv`: rankings of the original submission)
  -  [`extract.py`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/ground_truth/extract.py): Ground truth computation using the seven supported methods
  -  [`extract.sh`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/ground_truth/extract.sh): Script for generating the ground-truth feature importance rankings for the 20 evaluated datasets
  -  [`gini.py`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/ground_truth/gini.py): Script for computing the Gini index (ACK: [scikit-feature](https://github.com/jundongl/scikit-feature))
  -  [`laplacian.py`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/ground_truth/laplacian.py): Script for computing Laplacian Scores (ACK: [scikit-feature](https://github.com/jundongl/scikit-feature))
  -  [`utils.py`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/ground_truth/utils.py): Helper functions for ground truth extraction
- [`src/kipo/`](https://github.com/CEID-HPCLAB/K-IPO/tree/main/src/kipo): Core implementation of the K-IPO package
  -  [`generator.py`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/src/kipo/generator.py): Generation of augemented datasets using the supported generators
  -  [`importance.py`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/src/kipo/importance.py): Feature importance computation using the three supported XAI methods
  -  [`models.py`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/src/kipo/models.py): Definition of models used for evaluation in the experiments
  -  [`selector.py`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/src/kipo/selector.py): Core backbone class of K-IPO
  - [`sofi.py`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/src/kipo/sofi.py): Source code of [Sparseness-Optimized Feature Importance (SOFI)](https://github.com/gnapoles/sofi-explainer) explainer
  - [`utils.py`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/src/kipo/utils.py): Helper functions
- [`config.yml`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/config.yml): Configuration file for demo example
- [`demo.ipynb`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/demo.ipynb): End-to-end pipeline for data generation and evaluation on the [AI4I2020](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) predictive maintenance dataset
- [`example.py`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/example.py): K-IPO API demonstration
- [`pyproject.toml`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/pyproject.toml): Project configuration file containing package metadata and dependency specifications
- [`requirements.txt`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/requirements.txt): Python dependencies
- [`setup.py`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/setup.py): Deprecated setup script for the K-IPO package
- [`setup.sh`](https://github.com/CEID-HPCLAB/K-IPO/blob/main/setup.sh): Script for setting up the K-IPO package environment and installing the required dependencies

## Citation

If you find K-IPO useful for your research, please cite:
```bibtex
@article{Tyrovolas2026,
    title = {K-IPO: Kendall-constrained Importance Preserving Oversampling for Imbalanced Tabular Data}, 
    author = {Marios Tyrovolas and Argiris Sofotasios and Dimitris Metaxakis and Georgios Mermigkis and 
              George Georgoulas and Panagiotis Hadjidoukas and Chrysostomos Stylios},
    year = {2026},
    eprint = {2607.16478},
    archivePrefix = {arXiv}
}
```

## Acknowledgments

This work has been supported by project MIS 5154714 of the National Recovery and Resilience Plan Greece 2.0, funded by the European Union under the NextGenerationEU Program.


[open-mpi-link]: https://www.open-mpi.org/
[mpich-link]: https://www.mpich.org/
