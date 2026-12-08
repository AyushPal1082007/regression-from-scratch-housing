# Linear Regression from Scratch and Using Scikit-learn

## Overview

This project explores the implementation of Linear Regression using different approaches, including building the algorithm from scratch and using Scikit-learn.

The project uses the California Housing dataset to understand how different features influence house prices and how Linear Regression can be used for prediction.

## Objectives

- Understand the working of Linear Regression.
- Implement Linear Regression from scratch using Gradient Descent.
- Implement Linear Regression using the Normal Equation.
- Compare custom implementations with Scikit-learn.
- Understand the impact of learning rates.
- Evaluate regression models using different performance metrics.
- Visualize predictions and model performance.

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

It contains information about California housing districts.

### Important Features

- MedInc: Median income
- HouseAge: Average house age
- AveRooms: Average number of rooms
- AveBedrms: Average number of bedrooms
- Population: District population
- AveOccup: Average household occupancy
- Latitude: Geographic latitude
- Longitude: Geographic longitude

**Target Variable:** `MedHouseVal` (Median house value)

## Project Workflow

### 1. Data Exploration

- Loaded the California Housing dataset.
- Checked dataset shape and information.
- Explored statistical summaries.
- Visualized target variable distribution.
- Identified outliers using boxplots.
- Created a correlation heatmap.
- Explored relationships between features and house prices.

### 2. Data Preprocessing

- Removed observations with capped house values.
- Separated independent and dependent variables.
- Split the dataset into training and testing sets.
- Handled extreme values.
- Applied StandardScaler to numerical features.

### 3. Linear Regression from Scratch

Implemented a custom Linear Regression model using Gradient Descent.

Concepts covered:

- Weight initialization
- Bias initialization
- Prediction function
- Mean Squared Error cost function
- Gradient calculation
- Weight updates
- Learning rate
- Cost history

### 4. Normal Equation

Implemented Linear Regression using the Normal Equation.

This approach calculates the optimal coefficients mathematically without iterative gradient updates.

### 5. Linear Regression Using Scikit-learn

Used Scikit-learn's `LinearRegression()` to train another model on the same dataset.

Compared the coefficients obtained from:

- Gradient Descent
- Normal Equation
- Scikit-learn

### 6. Model Evaluation

Implemented regression evaluation metrics manually and compared them with Scikit-learn.

Metrics include:

- Mean Squared Error (MSE)
- Mean Absolute Error (MAE)
- R-squared (R2)

## Visualizations

- Target variable distribution
- Feature boxplots
- Correlation heatmap
- Income vs house price scatter plot
- Geographic house price distribution
- Gradient Descent cost curves
- Learning rate comparison
- Regression coefficient comparison
- Actual vs predicted values
- Residual analysis

## Key Learnings

- Understanding how Linear Regression works internally.
- Implementing Gradient Descent without relying on built-in regression models.
- Understanding the Normal Equation.
- Learning how learning rates affect convergence.
- Understanding the importance of feature scaling.
- Comparing custom implementations with Scikit-learn.
- Evaluating regression models using MSE, MAE and R2.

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

Start Jupyter Notebook:

```bash
jupyter notebook
```

Open the notebook and execute the cells sequentially.

## Conclusion

This project provides a practical understanding of Linear Regression by implementing the algorithm from scratch and comparing it with Scikit-learn.

It demonstrates how Gradient Descent and the Normal Equation work, how preprocessing affects model performance, and how regression metrics help evaluate predictions.

---

**Author:** Ayush Pal

**Tools:** Python | NumPy | Pandas | Scikit-learn | Matplotlib | Seaborn
