# Linear and Logistic Regression from Scratch and Using Scikit-learn

## Overview

This project explores two fundamental Machine Learning algorithms: Linear Regression and Logistic Regression.

Both algorithms are implemented from scratch using NumPy and compared with their Scikit-learn implementations.

The project uses the California Housing dataset to predict house values using Linear Regression and classify houses into high-value and low-value categories using Logistic Regression.

It focuses on understanding the mathematics behind both algorithms, Gradient Descent, model evaluation and the differences between custom implementations and Scikit-learn.

## Objectives

- Understand Linear Regression and Logistic Regression.
- Implement both algorithms from scratch using NumPy.
- Understand Gradient Descent and weight updates.
- Implement the Normal Equation for Linear Regression.
- Compare custom implementations with Scikit-learn.
- Understand the effect of different learning rates.
- Apply feature scaling and data preprocessing.
- Evaluate regression and classification models.
- Visualize model performance and training progress.

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

## Dataset

**California Housing Dataset**

The dataset is obtained using Scikit-learn's built-in `fetch_california_housing()` function.

### Dataset Information

- Total Samples: 20,640
- Features: 8
- Target: Median House Value

### Features

- MedInc: Median Income
- HouseAge: Average House Age
- AveRooms: Average Number of Rooms
- AveBedrms: Average Number of Bedrooms
- Population: District Population
- AveOccup: Average Household Occupancy
- Latitude: Geographic Latitude
- Longitude: Geographic Longitude

**Target Variable:** `MedHouseVal`

## Project Workflow

### 1. Data Exploration and Preprocessing

- Loaded the California Housing dataset.
- Explored dataset shape and information.
- Removed observations with capped house values (5.0).
- Separated features and target variable.
- Split data into training and testing sets (80:20).
- Handled extreme values using 99th percentile capping.
- Applied StandardScaler to numerical features.
- Avoided data leakage by fitting the scaler only on training data.

### 2. Linear Regression from Scratch

Implemented Linear Regression using NumPy and Gradient Descent.

#### Concepts Covered

- Weight and bias initialization
- Prediction using linear equations
- Mean Squared Error cost function
- Gradient calculation
- Weight updates
- Bias updates
- Learning rate
- Cost history visualization

The model learns the relationship between housing features and median house values by minimizing prediction errors.

### 3. Linear Regression Using Normal Equation

Implemented the Normal Equation to calculate model coefficients directly without iterative Gradient Descent.

Formula:

`θ = (XᵀX)⁻¹Xᵀy`

The implementation uses the pseudo-inverse for numerical stability.

Compared the coefficients obtained from:

- Gradient Descent
- Normal Equation
- Scikit-learn Linear Regression

### 4. Learning Rate Experiment

Experimented with different learning rates:

- 0.001
- 0.01
- 0.1
- 0.5

Visualized the cost reduction over iterations to understand how learning rate affects convergence.

### 5. Linear Regression Using Scikit-learn

Implemented Linear Regression using:

`LinearRegression()`

Compared the learned coefficients and predictions with the custom implementation.

### 6. Linear Regression Evaluation

Implemented evaluation metrics manually and compared them with Scikit-learn.

Metrics:

- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- Mean Absolute Error (MAE)
- R-squared (R²)

### 7. Logistic Regression: Binary Classification

Converted the continuous house value target into two classes using the median training house value.

Class labels:

- 0: Low-value houses
- 1: High-value houses

Implemented Logistic Regression from scratch using NumPy.

#### Concepts Covered

- Sigmoid activation function
- Probability prediction
- Binary Cross-Entropy loss
- Gradient Descent
- Weight and bias updates
- Classification threshold (0.5)
- Loss history visualization

### 8. Logistic Regression Using Scikit-learn

Implemented Logistic Regression using Scikit-learn's `LogisticRegression()`.

Disabled regularization using `penalty=None` to make the comparison closer to the custom implementation.

Compared the learned coefficients between both approaches.

### 9. Logistic Regression Evaluation

Implemented classification metrics manually and compared them with Scikit-learn.

Metrics:

- Accuracy
- Precision
- Recall
- F1-Score

Also generated:

- Confusion Matrix
- ROC Curve
- ROC-AUC
- Prediction probability comparisons

## Results

### Linear Regression Results

| Metric | From Scratch | Scikit-learn |
|---|---:|---:|
| MSE | 0.3699 | 0.3699 |
| RMSE | 0.6082 | 0.6082 |
| MAE | 0.4546 | 0.4546 |
| R² | 0.6142 | 0.6142 |

The custom Gradient Descent implementation produced results very close to Scikit-learn and the Normal Equation.

### Logistic Regression Results

| Metric | From Scratch | Scikit-learn |
|---|---:|---:|
| Accuracy | 0.8270 | 0.8328 |
| Precision | 0.8209 | 0.8207 |
| Recall | 0.8302 | 0.8457 |
| F1-Score | 0.8256 | 0.8330 |

Scikit-learn achieved slightly better overall classification performance, while both implementations produced comparable results.

## Visualizations

The notebook includes:

- Dataset exploration plots
- Correlation heatmap
- Feature distribution plots
- Gradient Descent cost curve
- Learning rate comparison
- Regression coefficient comparison
- Actual vs Predicted values
- Residual analysis
- Sigmoid activation function
- Logistic Regression loss curve
- Classification performance comparison
- Confusion Matrix
- ROC Curve

## Installation and Setup

Clone the repository:

```bash
git clone <repository-url>
```

Navigate to the project directory:

```bash
cd <repository-folder>
```

Install the required libraries:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
```

## Running the Project

Start Jupyter Notebook:

```bash
jupyter notebook
```

Open the notebook:

`Implementation_of_regression_from_scratch_and_via_scikit_learn.ipynb`

Run the cells sequentially to explore data preprocessing, model implementation, training, evaluation and visualization.

## Key Learnings

- Understanding the difference between regression and classification.
- Implementing Linear Regression using Gradient Descent.
- Understanding the Normal Equation.
- Implementing Logistic Regression using the Sigmoid function.
- Understanding Binary Cross-Entropy loss.
- Learning how learning rates affect convergence.
- Implementing machine learning algorithms without relying entirely on built-in models.
- Comparing custom implementations with Scikit-learn.
- Evaluating regression and classification models using appropriate metrics.

## Conclusion

This project provides a practical understanding of Linear Regression and Logistic Regression by implementing both algorithms from scratch and comparing them with Scikit-learn.

It demonstrates how Gradient Descent optimizes model parameters, how the Normal Equation calculates regression coefficients, and how Logistic Regression uses probabilities for binary classification.

The project highlights the importance of understanding the mathematical foundations behind Machine Learning algorithms rather than simply using pre-built libraries.

---

**Author:** Ayush Pal


**Tools:** Python | NumPy | Pandas | Scikit-learn | Matplotlib | Seaborn
