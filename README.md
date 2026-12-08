# Regression and Logistic Regression from Scratch

Linear regression and logistic regression implemented with **NumPy only**, then compared against **scikit-learn** on the California Housing dataset. Built in Google Colab.



---

## Objective
Understand how regression models work internally by writing the algorithms by hand (gradient descent, cost functions, metrics), then verify them against scikit-learn.

## Dataset
**California Housing**, loaded directly with `sklearn.datasets.fetch_california_housing`, so no download is needed.

| Task | Target |
|---|---|
| Regression | `MedHouseVal`, median house price (units of $100,000) |
| Classification | High value (1) vs low value (0), where high means price above the median |

## Workflow

1. **EDA**: price distribution, outliers, correlation heatmap, income vs price, location map coloured by price
2. **Preprocessing**: remove capped prices (>= 5.0), clip outliers at the 99th percentile, train/test split, standardize features (needed for gradient descent)
3. **Linear regression from scratch**: gradient descent with MSE cost, plus the **normal equation**
4. **Learning rate experiment**: cost curves for different step sizes
5. **Linear regression with scikit-learn**: weight comparison across all three methods
6. **Regression metrics** (MSE, RMSE, MAE, R2) written by hand and checked against sklearn
7. **Logistic regression from scratch**: sigmoid, binary cross-entropy, gradient descent
8. **Logistic regression with scikit-learn** (`penalty=None` for a fair comparison)
9. **Classification metrics** (accuracy, precision, recall, F1) by hand, plus confusion matrices and ROC curves

## Key Findings
- Gradient descent, the normal equation and scikit-learn give nearly identical weights.
- Feature scaling is essential for gradient descent to converge quickly.
- The learning rate matters: too small is slow, too large can diverge.
- Logistic regression outputs probabilities, and a 0.5 threshold turns them into classes.
- Tiny differences from scikit-learn are expected because it uses a different optimizer.

## Tech Stack
Python, NumPy, pandas, scikit-learn, Matplotlib, Seaborn


**Locally**
```bash
git clone https://github.com/YOUR_USERNAME/regression-from-scratch-housing.git
cd regression-from-scratch-housing
pip install -r requirements.txt
jupyter notebook
```

`requirements.txt`
```
numpy
pandas
matplotlib
seaborn
scikit-learn
```
