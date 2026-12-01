# Kaggle Titanic Survival Prediction

A binary classification project comparing logistic regression, RBF support vector machines, and random forests on the [Kaggle Titanic competition](https://www.kaggle.com/competitions/titanic). The selected RBF SVM uses grouped passenger titles and achieved **84.06% mean five-fold cross-validation accuracy** in the experiment notebook.

## Reproduce the selected model

Use Python 3.12. Download the [competition data](https://www.kaggle.com/competitions/titanic/data) and put `train.csv` and `test.csv` in `data/`.

```bash
git clone https://github.com/Fabius-Rebero/Titanic_frebero.git
cd Titanic_frebero
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python train.py
```

The script reports five-fold accuracy, precision, recall, F1, and ROC-AUC, then fits on all labeled passengers and writes `outputs/submission.csv` with the columns `PassengerId` and `Survived`. Use `--data-dir` and `--output` to override the paths.

## Approach

- Compared age-imputation strategies by masking known ages. The selected approach fills missing ages with medians by title and passenger class, then falls back to title and global medians. It also records whether each age was missing.
- Derived title groups from passenger names and cabin availability from the presence of a cabin entry. Evaluated family size and family groups during feature ablation.
- Median-imputed and scaled numeric features, then one-hot encoded passenger class, sex, embarkation port, and title group. Each cross-validation fold learns its preprocessing from its own training rows.
- Selected the title-group RBF SVM with `C=50` and `gamma=0.01`. The selected feature set uses the original sibling/spouse and parent/child counts.

## Experiment results

| Configuration | Mean CV accuracy | F1 | ROC-AUC |
| --- | ---: | ---: | ---: |
| Tuned logistic regression | 83.05% | 0.7734 | 0.8740 |
| Tuned RBF SVM with raw titles | 83.73% | 0.7769 | 0.8615 |
| Tuned RBF SVM with grouped titles | **84.06%** | **0.7805** | 0.8634 |
| Tuned RBF SVM with family and title groups | 83.73% | 0.7756 | 0.8655 |
| Tuned random forest | 83.84% | 0.7726 | **0.8782** |

Scores come from the saved five-fold stratified experiments. The title-group SVM had the highest mean accuracy and F1, while the tuned random forest had the highest ROC-AUC. Because the same folds guided feature and hyperparameter selection, these scores can be optimistic. The reported best Kaggle public leaderboard accuracy was approximately **78.4%**.

## Repository layout

| File | Purpose |
| --- | --- |
| [train.py](train.py) | Evaluate the selected model and generate a submission |
| [requirements.txt](requirements.txt) | Install the local training dependencies |
| [notebooka56c23d05b.ipynb](notebooka56c23d05b.ipynb) | Review the original Kaggle exploration, comparisons, and saved plots |

The experiment notebook is an archived Kaggle export with platform-specific paths and some cells that depend on previous interactive state. Use the command-line workflow for a fresh run of the selected model. Download the data from Kaggle under the competition terms.
