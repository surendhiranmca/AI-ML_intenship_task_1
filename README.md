# Task 1: Data Cleaning & Preprocessing

**AI & ML Internship — Elevate Labs**

## 📊 Dataset
- **Source**: Titanic Dataset
- **Initial Size**: 891 rows, 12 columns
- **Final Size**: 749 rows (after outlier removal)
- **Tools**: Python, Pandas, NumPy, Matplotlib, Seaborn, scikit-learn

## 🎯 Objective
Clean and prepare the raw Titanic dataset so it is ready for machine learning models by:
- Handling missing values
- Encoding categorical features
- Scaling numerical features
- Removing outliers

## 🔧 Project Structure
```
AI-ML_intenship_task_1/
│
├── data/
│   ├── train.csv                    # Original Titanic dataset
│   └── titanic_cleaned.csv          # Cleaned dataset (output)
│
├── titanic_data_cleaning.py         # Main data cleaning script
├── README.md                        # Project documentation
├── Task1-Report.pdf                 # Detailed report with visualizations
└── requirements.txt                 # Python dependencies
```

## 📋 Data Cleaning Pipeline

### 1. Import & Explore the Data
- Loaded dataset with Pandas
- Inspected with `info()`, `describe()`, and `isnull().sum()`
- Visualized missing values with heatmap

**Missing Values Detected:**
| Column | Missing | % Missing |
|--------|---------|-----------|
| Age | 177 | 19.87% |
| Cabin | 687 | 77.10% |
| Embarked | 2 | 0.22% |

### 2. Handle Missing Values
- **Age** → Filled with median age of passenger's Pclass + Sex group
- **Embarked** → Filled with mode (S)
- **Cabin** → ~77% missing, replaced with binary `HasCabin` feature and dropped

```python
df['Age'] = df.groupby(['Pclass','Sex'])['Age'].transform(lambda s: s.fillna(s.median()))
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
df['HasCabin'] = df['Cabin'].notnull().astype(int)
df = df.drop(columns=['Cabin'])
```

### 3. Feature Engineering
- Extracted **Title** (Mr, Mrs, Miss, Master, Rare) from Name column
- Created **FamilySize** = SibSp + Parch + 1
- Dropped identifier columns: PassengerId, Name, Ticket

### 4. Encode Categorical Features
- **Sex** → Label encoding (male = 0, female = 1)
- **Embarked, Title** → One-hot encoding with `drop_first=True`

```python
df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
df = pd.get_dummies(df, columns=['Embarked','Title'], drop_first=True, dtype=int)
```

### 5. Detect & Remove Outliers
- Visualized outliers using boxplots
- Applied **IQR rule**: values outside Q1 − 1.5·IQR and Q3 + 1.5·IQR
- **Age**: 33 outliers removed
- **Fare**: 109 outliers removed
- Dataset size: 891 → 749 rows

### 6. Standardize Numerical Features
- Applied **StandardScaler** (z-score normalization)
- Features standardized: Age, Fare, SibSp, Parch, FamilySize
- Result: mean = 0, standard deviation = 1

### 7. Result
✅ Cleaned dataset saved as `data/titanic_cleaned.csv`
- **749 rows**
- **No missing values**
- **All numeric features**
- **Ready for ML modeling**

## 🚀 Usage

### Installation
```bash
# Clone the repository
git clone https://github.com/surendhiranmca/AI-ML_intenship_task_1.git
cd AI-ML_intenship_task_1

# Install dependencies
pip install -r requirements.txt
```

### Running the Script
```bash
# Make sure train.csv is in the data/ folder
python titanic_data_cleaning.py
```

### Output Files
The script generates:
- `data/titanic_cleaned.csv` - Cleaned dataset
- `missing_values_heatmap.png` - Visualization of missing data
- `outliers_before.png` - Boxplots before outlier removal
- `outliers_after.png` - Boxplots after outlier removal
- `distributions_before_standardization.png` - Feature distributions before scaling
- `distributions_after_standardization.png` - Feature distributions after scaling

## 📚 Key Concepts

### Types of Missing Data
- **MCAR** (Missing Completely At Random): Missingness is unrelated to any data
- **MAR** (Missing At Random): Missingness depends on other observed variables
- **MNAR** (Missing Not At Random): Missingness depends on the missing value itself

### Normalization vs Standardization
- **Normalization (Min-Max)**: Rescales values to 0-1 using (x − min)/(max − min), sensitive to outliers
- **Standardization (Z-score)**: Gives mean=0, std=1 using (x − mean)/std, suits linear models, SVM, PCA

### Label Encoding vs One-Hot Encoding
- **Label Encoding**: Maps categories to integers; compact but implies order
- **One-Hot Encoding**: Creates binary column per category; avoids false ordering, increases dimensionality

## 📊 Interview Questions Covered

1. ✅ What are the different types of missing data?
2. ✅ How do you handle categorical variables?
3. ✅ What is the difference between normalization and standardization?
4. ✅ How do you detect outliers?
5. ✅ Why is preprocessing important in ML?
6. ✅ What is one-hot encoding vs label encoding?
7. ✅ How do you handle data imbalance?
8. ✅ Can preprocessing affect model accuracy?

## 🛠️ Technologies Used
- **Python 3.x**
- **Pandas** - Data manipulation
- **NumPy** - Numerical computing
- **Matplotlib** - Data visualization
- **Seaborn** - Statistical visualization
- **scikit-learn** - Machine learning utilities (StandardScaler)

## 📝 Notes
- Dataset reduced from 891 to 749 rows due to outlier removal
- All features are now numeric and ready for ML algorithms
- Scaling performed using StandardScaler for compatibility with distance-based algorithms
- One-hot encoding used to avoid false ordering in categorical features

## 👨‍💻 Author
**Surendhiran MCA**
- GitHub: [@surendhiranmca](https://github.com/surendhiranmca)

## 📄 License
This project is for educational purposes as part of the AI & ML Internship at Elevate Labs.

---
*For detailed visualizations and analysis, refer to Task1-Report.pdf*
