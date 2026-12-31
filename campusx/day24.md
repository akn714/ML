# Feature Scaling – Standardization

### 1. Feature Scaling
- Converts features with different ranges into a similar scale.
- Important for distance-based and gradient-based ML algorithms.
- Two main techniques: Standardization and Normalization.

### 2. Standardization (Z-score)
- Transforms data so that:
  - Mean = 0
  - Standard Deviation = 1
- Formula:

  $$[
  z = \frac{x - \mu}{\sigma}
  ]$$

  where μ = mean and σ = standard deviation.

- Centers data around zero and adjusts its spread.
- Does not change the overall shape of the distribution.

### 3. Implementation Rules
- Split data into training and testing sets first.
- Fit the scaler only on training data.
- Transform both training and testing data using the same scaler.
- In Python, use `StandardScaler()`.

### 4. Outliers
- Standardization does not remove outliers.
- Outliers can still affect the mean and standard deviation.

### 5. When to Use Standardization
**Recommended for:**
- KNN and K-Means
- PCA
- Gradient Descent
- Logistic and Linear Regression
- Neural Networks

**Generally not required for:**
- Decision Trees
- Random Forest
- Other tree-based models

### Quick Revision
- Standardization = Mean 0, Standard Deviation 1.
- It changes the scale, not the distribution's shape.
- Always fit on training data only.
- It does not eliminate outliers.