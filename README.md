# Breast cancer classification from biopsy cell features

Can a few numbers measured on cell nuclei tell a benign breast tumour from a malignant one? We compared Logistic Regression, Random Forest, Gradient Boosting and a soft-voting ensemble on the Breast Cancer Wisconsin (Diagnostic) dataset, paying particular attention to missed cancers.

Course project (Machine Learning), MSc Applied Computational Life Sciences, ZHAW, by Jesus Esteban and Triantafyllia Giora.

## Result in one line

The voting ensemble classified 113 of 114 held-out test samples correctly (**99.1% accuracy, ROC-AUC 0.997**) and missed 1 of 42 cancers. Because the test set is small, 5-fold cross-validation on the training data gives the more realistic estimate: **97.6% ± 0.8% accuracy, ROC-AUC 0.994 ± 0.005**.

## Data

569 fine-needle aspiration (FNA) samples, 357 benign and 212 malignant (Wolberg et al., 1995). Each sample has 30 features: the mean, standard error and worst value of 10 nucleus measurements (radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, fractal dimension). The notebook loads the copy bundled with scikit-learn, so it runs without a download.

![Distributions of five key features by diagnosis](figures/feature_distributions.png)

## Method

1. Stratified 80/20 train/test split (455 / 114 samples). The test set is used only for the final evaluation.
2. Compared four ways of handling the 63/37 class imbalance (none, class weights, SMOTE, undersampling) with 5-fold cross-validation on the training set. SMOTE and undersampling sit inside the pipeline, so they only ever see training folds.
3. Tuned Random Forest and Gradient Boosting with grid search (5-fold CV, scored on balanced accuracy).
4. Combined Logistic Regression + SMOTE, the tuned Random Forest and Gradient Boosting + SMOTE in a soft-voting ensemble.
5. Evaluated on the test set with clinical metrics (sensitivity, specificity, missed cancers), then cross-validated the ensemble to see how stable the numbers are.

## Results

Held-out test set (114 samples, 42 malignant):

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Missed cancers |
|---|---|---|---|---|---|---|
| Logistic Regression + SMOTE | 0.974 | 0.976 | 0.952 | 0.964 | 0.994 | 2 |
| Random Forest (tuned) | 0.974 | 1.000 | 0.929 | 0.963 | 0.993 | 3 |
| Gradient Boosting + SMOTE (tuned) | 0.982 | 0.976 | 0.976 | 0.976 | 0.998 | 1 |
| **Voting ensemble** | **0.991** | **1.000** | **0.976** | **0.988** | **0.997** | **1** |

Voting ensemble, 5-fold cross-validation on the training set (455 samples):

| Accuracy | Balanced accuracy | ROC-AUC | Recall (malignant) |
|---|---|---|---|
| 0.976 ± 0.008 | 0.974 ± 0.009 | 0.994 ± 0.005 | 0.965 ± 0.022 |

<p float="left">
  <img src="figures/roc_curves.png" width="52%" alt="ROC curves of all models on the test set" />
  <img src="figures/confusion_matrix_ensemble.png" width="46%" alt="Confusion matrix of the voting ensemble" />
</p>

## What we learned

- **A missed cancer matters more than accuracy.** The ensemble's cross-validated recall on malignant samples is about 96.5%, so roughly 1 cancer in 30 would still be missed. Lowering the decision threshold would trade false alarms for fewer missed cancers, which is the right trade in a screening setting.
- **Small test sets flatter models.** On 114 samples a single error is almost one percentage point. The cross-validated numbers are a few points lower than the test-set numbers and are the ones we would quote.
- **Imbalance handling barely mattered here.** Across models, the choice of method changed cross-validated balanced accuracy by at most about 1.6 points; a 63/37 split is mild.

## Run it

```bash
git clone https://github.com/triantafylliagiora/breast-cancer-classification.git
cd breast-cancer-classification
pip install -r requirements.txt
jupyter notebook breast_cancer_classification.ipynb
```

The full notebook runs in under 2 minutes on a laptop (most of it is the grid search). All random steps use seed 42.

## Reference

Wolberg W.H., Street W.N., Mangasarian O.L. (1995). Breast Cancer Wisconsin (Diagnostic). UCI Machine Learning Repository. https://doi.org/10.24432/C5DW2B

## Authors

- Jesus Esteban
- Triantafyllia Giora ([@triantafylliagiora](https://github.com/triantafylliagiora))

MIT licence, see `LICENSE`.
