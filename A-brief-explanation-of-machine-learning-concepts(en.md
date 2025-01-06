# Multiple Regression
Multiple regression is a type of linear regression that uses multiple features. It can be expressed using a plane equation:

**Target Value = a * Feature1 + b * Feature2 + Intercept**

When multiple features are available, new features can be created by combining them. For example, multiplying the length and height of a book creates a **book area** feature. This process is called **feature engineering**.

Scikit-learn provides various classes to transform or preprocess features, known as **transformers**. One such transformer is the `PolynomialFeatures` class. By default, it:
- Squares each feature.
- Adds a bias term (1).
- Creates cross-product terms of the features.

Since Scikit-learn linear models automatically include an intercept, you should set `include_bias=False` to avoid unnecessary bias terms. However, be cautious, as adding too many features may lead to **overfitting**.

A multiple regression model is trained similarly to a linear regression model. You can use **`LinearRegression`** in Scikit-learn for training.

---

# Regularization
**Regularization** helps prevent overfitting by reducing the magnitude of the coefficients in linear regression models.

Two commonly used regularization techniques are:
- **Ridge regression**, which penalizes the squared magnitude of coefficients.
- **Lasso regression**, which penalizes the absolute magnitude of coefficients.

Generally, ridge regression is more stable, but lasso regression can reduce coefficients to zero, making it useful for feature selection.

The **alpha** parameter controls the regularization strength. You can find the optimal alpha by iterating through different values and visualizing the results.

Additionally, you can use `pd.unique()` in pandas to check unique values in a column (e.g., fish types). Specific features from a dataset can be extracted using:
```python
selected_features = df[['FeatureName']].to_numpy()
```
Data should also be standardized (e.g., using `StandardScaler`) to avoid biases due to varying feature scales.

---

# Logistic Regression
Logistic regression is a **classification** model that learns a linear equation. For example:

 z=a*(x1)+b*(x2)+......+f

Here, z can take any real value. To convert z into a probability, the **sigmoid function** is used. The sigmoid function outputs values between 0 and 1 and is defined as:

![image](https://github.com/user-attachments/assets/6813731d-71f7-49d9-96b5-f082a9382182)

In Scikit-learn, logistic regression is implemented using **`LogisticRegression`**. Probabilities can be accessed with `predict_proba`.

Logistic regression includes **L2 regularization** (similar to ridge regression). The regularization strength is controlled by the **C** parameter (inverse of alpha). Smaller values of C imply stronger regularization.

For **multiclass classification**, logistic regression uses the **softmax** function. For class i , the probability is calculated as:

s1 = ![image](https://github.com/user-attachments/assets/39c922cb-cb95-4bdb-918f-75f94b565102)

---

# Stochastic Gradient Descent (SGD)
**Stochastic Gradient Descent (SGD)** reduces computational burden by using random samples from the training set during learning. The process is as follows:
1. Randomly select a sample or mini-batch.
2. Update model parameters based on this subset.
3. Repeat until all data is used (one epoch).

Gradient descent types include:
- **Stochastic gradient descent** (one sample at a time).
- **Mini-batch gradient descent** (small batch of samples).
- **Batch gradient descent** (entire dataset).

Neural networks typically use **mini-batch gradient descent** due to large dataset sizes.

---

# Loss Function
A **loss function** measures the model's error. Lower values indicate better performance. Examples include:
- **Logistic loss** (for binary classification):
   -log(p), where  p  is the predicted probability of the correct class.
- **Cross-entropy loss** (for multiclass classification).
- **Mean absolute error (MAE)** or **mean squared error (MSE)** (for regression).

Scikit-learn’s **`SGDClassifier`** supports mini-batch learning. Its default loss is **hinge loss**, commonly used for SVMs:

loss={0,1-(y1*y)}

where (y) is the true label and ( y1) is the predicted value.

---

# Decision Tree
Decision trees split data using a series of yes/no questions. For example:

**Is today sunny? → Yes/No**

Scikit-learn’s **`DecisionTreeClassifier`** trains decision tree models. Key components include:
- **Root node**: The topmost node.
- **Leaf nodes**: The bottom nodes containing final predictions.

Visualization parameters:
- `max_depth`: Limits tree depth.
- `filled`: Colors nodes by class.
- `feature_names`: Displays feature names.

**Gini impurity** measures node purity:

$$
1 - (\text{negative proportion})^2 - (\text{positive proportion})^2
$$

Alternatively, **entropy** can measure impurity:

$$- p(\text{negative}) \cdot \log_2(p(\text{negative})) - p(\text{positive}) \cdot \log_2(p(\text{positive}))$$


Pruning (e.g., setting `max_depth`) prevents overfitting. Feature scaling is unnecessary for decision trees.

---

# Cross-Validation and Grid Search

## Cross-Validation
Cross-validation evaluates model performance by splitting data into training and validation sets. It prevents overfitting to the test set. For example, in **3-fold cross-validation**, the dataset is divided into three parts, each used once as a validation set.

Scikit-learn’s **`cross_validate`** automates this process. Note that data shuffling is not done by default and requires a splitter like `KFold` (for regression) or `StratifiedKFold` (for classification).

## Grid Search
**Grid search** finds optimal hyperparameters by testing all combinations. In Scikit-learn, use **`GridSearchCV`**:

1. Define parameters:
   ```python
   params = {'max_depth': [1, 2, 3]}
   ```
2. Create a grid search object:
   ```python
   gs = GridSearchCV(DecisionTreeClassifier(), params, n_jobs=-1)
   ```
3. Train with `fit` and retrieve the best model:
   ```python
   best_model = gs.best_estimator_
   ```

---

# Random Forest
**Random forests** are an ensemble method that creates multiple decision trees, combining their results to improve accuracy and robustness. Each tree is trained on a random subset of data, generated using **bootstrap sampling** (random sampling with replacement). This ensures diversity among trees.

## Features of Random Forests
- During training, a random subset of features is selected at each split:
  - For classification tasks, the number of features is $$\sqrt{\text{total features}}$$.
  - For regression tasks, all features are considered.
- Predictions are made by aggregating results:
  - **Classification**: Majority voting or average probabilities.
  - **Regression**: Averaging predictions.

## Advantages
- Handles both classification and regression tasks.
- Reduces overfitting by averaging multiple trees.
- Automatically handles feature importance ranking.

## Out-of-Bag (OOB) Error
Random forests utilize samples left out during bootstrap sampling (OOB samples) to validate model performance. This provides an internal estimate of generalization error without needing a separate validation set.

---

# Gradient Boosting
**Gradient boosting** builds an ensemble of shallow decision trees, with each tree correcting the errors of its predecessors. Scikit-learn’s **`GradientBoostingClassifier`** uses trees with a default depth of 3, balancing complexity and overfitting resistance.

Gradient boosting iteratively minimizes a loss function by adding trees that focus on correcting residual errors.

---

# Histogram-Based Gradient Boosting
This method bins features into discrete intervals, allowing for faster computation of splits. Missing values are naturally handled by reserving one bin for them.

Scikit-learn provides **`HistGradientBoostingClassifier`**, and popular alternatives include **XGBoost** and **LightGBM**.

---

# K-Means Clustering
K-means clustering groups data into \( k \) clusters:
1. Randomly initialize cluster centers.
2. Assign samples to the nearest center.
3. Update centers based on assigned samples.
4. Repeat until centers stabilize.

Use the **elbow method** to determine \( k \), observing where the inertia (sum of squared distances) significantly decreases.

---

# Principal Component Analysis (PCA)
**PCA** reduces dimensionality by identifying directions (principal components) with the most variance. This saves memory, improves computation, and can enhance model performance. For more details, refer to [[Mathematics-used-in-AI](https://github.com/chanyoung-shin/Mathematics-used-in-AI)](https://github.com/chanyoung-shin/Mathematics-used-in-AI).