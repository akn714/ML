# Feature Engineering – Day 23

## 1. Feature Engineering

**Definition:** Process of transforming raw data into useful features using domain knowledge to improve ML model performance.

**ML Pipeline:**
Data → Preprocessing → Feature Engineering → Model Training

Four main types:
1. Feature Transformation
2. Feature Construction
3. Feature Selection
4. Feature Extraction

![Feature Engineering](feature-engineering.png)

## 2. Feature Transformation

Changing existing features into a suitable format for ML algorithms.

**A. Missing Value Imputation**
- Handles missing values in datasets.
- Methods: Mean, Median, Mode or removing rows.

'''python
df['Age'] = df['Age'].fillna(df['Age'].median())
'''

**B. Categorical Encoding**
Converts categorical values into numerical values.

Example: Dog, Cat → One-Hot Encoding (1,0), (0,1).

'''python
pd.get_dummies(df['Animal'])
'''

**C. Binning**
Converts continuous values into categories.

Example: Age → Child, Teenager, Adult.

**D. Outlier Detection**
Identifies unusually high or low values that may negatively affect models like Linear Regression.

**E. Feature Scaling**
Brings features with different ranges to comparable scales.

- Normalization: Scales values between 0 and 1.

  X' = (X - Xmin) / (Xmax - Xmin)

- Standardization: Mean = 0, Standard Deviation = 1.

  Z = (X - Mean) / Standard Deviation

## 3. Feature Construction

**Definition:** Creating new features by combining existing features using domain knowledge.

**Example: Titanic Dataset**

'''python
df['Family_Size'] = df['SibSp'] + df['Parch'] + 1
'''

Creates a new column representing total family members.

Other techniques: Binning and Feature Grouping.

## 4. Feature Selection

**Definition:** Selecting important existing features and removing irrelevant ones.

Benefits:
- Reduces dimensionality.
- Improves training speed.
- Can improve model performance.

**Example: MNIST**
- Images have 28 × 28 pixels = 784 features.
- Select important pixels instead of using all 784.

Techniques: Forward Selection, Backward Elimination.

## 5. Feature Extraction

**Definition:** Creating a new set of features from existing features using mathematical techniques.

**PCA (Principal Component Analysis):**
- Converts original features into new features called Principal Components.
- Reduces dimensions while retaining maximum possible variance.

Other technique: LDA (Linear Discriminant Analysis).

## Feature Selection vs Feature Extraction

| Feature Selection | Feature Extraction |
|---|---|
| Selects existing features. | Creates new features. |
| Removes irrelevant columns. | Transforms original features. |
| Example: Selecting important pixels. | Example: PCA. |

## Quick Revision

| Technique | Purpose |
|---|---|
| Imputation | Handle missing values |
| Encoding | Convert categories into numbers |
| Binning | Group numerical values |
| Outlier Detection | Identify unusual values |
| Scaling | Bring features to comparable scales |
| Construction | Create new features |
| Selection | Select important features |
| Extraction | Create reduced feature representations |