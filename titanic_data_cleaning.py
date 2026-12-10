"""
Task 1: Data Cleaning & Preprocessing
AI & ML Internship — Elevate Labs
Dataset: Titanic (891 rows, 12 columns)
Tools: Python, Pandas, NumPy, Matplotlib, Seaborn, scikit-learn

Objective: Clean and prepare the raw Titanic dataset for machine learning
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
sns.set_style('whitegrid')

def load_and_explore_data(filepath='data/train.csv'):
    """
    1. Import & explore the data
    Load dataset and inspect with info(), describe() and isnull().sum()
    """
    print("=" * 60)
    print("STEP 1: IMPORT & EXPLORE DATA")
    print("=" * 60)
    
    df = pd.read_csv(filepath)
    
    print(f"\nDataset shape: {df.shape}")
    print("\nFirst few rows:")
    print(df.head())
    
    print("\nDataset info:")
    df.info()
    
    print("\nMissing values:")
    missing = df.isnull().sum()
    missing_percent = (missing / len(df) * 100).round(2)
    missing_df = pd.DataFrame({
        'Column': missing.index,
        'Missing': missing.values,
        '% Missing': missing_percent.values
    })
    print(missing_df[missing_df['Missing'] > 0])
    
    # Visualize missing values
    plt.figure(figsize=(12, 6))
    sns.heatmap(df.isnull(), cbar=False, yticklabels=False, cmap='viridis')
    plt.title('Missing Values Heatmap')
    plt.tight_layout()
    plt.savefig('missing_values_heatmap.png', dpi=300, bbox_inches='tight')
    print("\n✓ Missing values heatmap saved as 'missing_values_heatmap.png'")
    
    return df

def handle_missing_values(df):
    """
    2. Handle missing values
    - Age → median age of passenger's Pclass + Sex group
    - Embarked → mode (S)
    - Cabin → ~77% missing, replaced by binary HasCabin feature and dropped
    """
    print("\n" + "=" * 60)
    print("STEP 2: HANDLE MISSING VALUES")
    print("=" * 60)
    
    # Age: Fill with median of Pclass + Sex group
    df['Age'] = df.groupby(['Pclass', 'Sex'])['Age'].transform(
        lambda s: s.fillna(s.median())
    )
    print("\n✓ Age: Filled with median by Pclass + Sex group")
    
    # Embarked: Fill with mode
    df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
    print("✓ Embarked: Filled with mode (S)")
    
    # Cabin: Create HasCabin feature and drop original
    df['HasCabin'] = df['Cabin'].notnull().astype(int)
    df = df.drop(columns=['Cabin'])
    print("✓ Cabin: Replaced with binary HasCabin feature and dropped")
    
    print(f"\nMissing values after handling: {df.isnull().sum().sum()}")
    
    return df

def feature_engineering(df):
    """
    3. Feature engineering
    Extract Title from Name and create FamilySize = SibSp + Parch + 1
    Drop identifier columns: PassengerId, Name, Ticket
    """
    print("\n" + "=" * 60)
    print("STEP 3: FEATURE ENGINEERING")
    print("=" * 60)
    
    # Extract Title from Name
    df['Title'] = df['Name'].str.extract(' ([A-Za-z]+)\.', expand=False)
    
    # Group rare titles
    title_mapping = {
        'Mr': 'Mr', 'Miss': 'Miss', 'Mrs': 'Mrs', 'Master': 'Master',
        'Dr': 'Rare', 'Rev': 'Rare', 'Col': 'Rare', 'Major': 'Rare',
        'Mlle': 'Miss', 'Countess': 'Rare', 'Ms': 'Miss', 'Lady': 'Rare',
        'Jonkheer': 'Rare', 'Don': 'Rare', 'Dona': 'Rare', 'Mme': 'Mrs',
        'Capt': 'Rare', 'Sir': 'Rare'
    }
    df['Title'] = df['Title'].map(title_mapping)
    print("\n✓ Title extracted from Name (Mr, Mrs, Miss, Master, Rare)")
    
    # Create FamilySize
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
    print("✓ FamilySize created: SibSp + Parch + 1")
    
    # Drop identifier columns
    df = df.drop(columns=['PassengerId', 'Name', 'Ticket'])
    print("✓ Dropped identifier columns: PassengerId, Name, Ticket")
    
    print(f"\nDataset shape after feature engineering: {df.shape}")
    
    return df

def encode_categorical_features(df):
    """
    4. Encode categorical features
    - Sex → label encoding (male = 0, female = 1)
    - Embarked, Title → one-hot encoding with drop_first=True
    """
    print("\n" + "=" * 60)
    print("STEP 4: ENCODE CATEGORICAL FEATURES")
    print("=" * 60)
    
    # Label encode Sex
    df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
    print("\n✓ Sex: Label encoded (male = 0, female = 1)")
    
    # One-hot encode Embarked and Title
    df = pd.get_dummies(df, columns=['Embarked', 'Title'], drop_first=True, dtype=int)
    print("✓ Embarked, Title: One-hot encoded with drop_first=True")
    
    print(f"\nDataset shape after encoding: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    
    return df

def detect_and_remove_outliers(df):
    """
    5. Detect & remove outliers
    Use IQR rule (Q1 - 1.5*IQR, Q3 + 1.5*IQR) on Age and Fare
    Visualize with boxplots before and after
    """
    print("\n" + "=" * 60)
    print("STEP 5: DETECT & REMOVE OUTLIERS")
    print("=" * 60)
    
    initial_rows = len(df)
    
    # Visualize outliers before removal
    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    fig.suptitle('Before Outlier Removal', fontsize=16)
    
    numerical_cols = ['Age', 'Fare', 'SibSp', 'Parch', 'FamilySize']
    for i, col in enumerate(numerical_cols):
        axes[i].boxplot(df[col].dropna())
        axes[i].set_title(col)
        axes[i].set_ylabel('Value')
    
    plt.tight_layout()
    plt.savefig('outliers_before.png', dpi=300, bbox_inches='tight')
    print("\n✓ Boxplots before outlier removal saved")
    
    # Apply IQR rule to Age and Fare
    outlier_counts = {}
    for col in ['Age', 'Fare']:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
        outlier_counts[col] = len(outliers)
        
        df = df[(df[col] >= lower_bound) & (df[col] <= upper_bound)]
    
    print(f"\n✓ Age outliers removed: {outlier_counts['Age']}")
    print(f"✓ Fare outliers removed: {outlier_counts['Fare']}")
    print(f"✓ Dataset rows: {initial_rows} → {len(df)}")
    
    # Visualize after removal
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    fig.suptitle('After Outlier Removal', fontsize=16)
    
    for i, col in enumerate(['Age', 'Fare']):
        axes[i].boxplot(df[col].dropna())
        axes[i].set_title(col)
        axes[i].set_ylabel('Value')
    
    plt.tight_layout()
    plt.savefig('outliers_after.png', dpi=300, bbox_inches='tight')
    print("✓ Boxplots after outlier removal saved")
    
    return df

def standardize_numerical_features(df):
    """
    6. Standardize numerical features
    Apply StandardScaler (z-score: mean 0, std 1) to Age, Fare, SibSp, Parch, FamilySize
    """
    print("\n" + "=" * 60)
    print("STEP 6: STANDARDIZE NUMERICAL FEATURES")
    print("=" * 60)
    
    numerical_cols = ['Age', 'Fare', 'SibSp', 'Parch', 'FamilySize']
    
    # Visualize distributions before standardization
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle('Before Standardization', fontsize=16)
    
    for i, col in enumerate(['Age', 'Fare']):
        axes[i].hist(df[col], bins=30, edgecolor='black', alpha=0.7)
        axes[i].set_title(f'{col} Distribution')
        axes[i].set_xlabel(col)
        axes[i].set_ylabel('Count')
    
    plt.tight_layout()
    plt.savefig('distributions_before_standardization.png', dpi=300, bbox_inches='tight')
    
    # Apply StandardScaler
    scaler = StandardScaler()
    df[numerical_cols] = scaler.fit_transform(df[numerical_cols])
    
    print(f"\n✓ Standardized features: {', '.join(numerical_cols)}")
    print("✓ Method: StandardScaler (mean=0, std=1)")
    
    # Visualize distributions after standardization
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle('After Standardization', fontsize=16)
    
    for i, col in enumerate(['Age', 'Fare']):
        axes[i].hist(df[col], bins=30, edgecolor='black', alpha=0.7)
        # Add normal distribution curve
        from scipy import stats
        mu, std = df[col].mean(), df[col].std()
        x = np.linspace(df[col].min(), df[col].max(), 100)
        axes[i].plot(x, len(df) * stats.norm.pdf(x, mu, std) * (df[col].max() - df[col].min()) / 30,
                    'r-', linewidth=2, label='Normal')
        axes[i].set_title(f'{col} (standardized)')
        axes[i].set_xlabel(col)
        axes[i].set_ylabel('Count')
        axes[i].legend()
    
    plt.tight_layout()
    plt.savefig('distributions_after_standardization.png', dpi=300, bbox_inches='tight')
    print("✓ Distribution plots saved")
    
    return df

def save_cleaned_data(df, filepath='data/titanic_cleaned.csv'):
    """
    7. Save the cleaned dataset
    """
    print("\n" + "=" * 60)
    print("STEP 7: SAVE CLEANED DATA")
    print("=" * 60)
    
    df.to_csv(filepath, index=False)
    
    print(f"\n✓ Cleaned dataset saved: {filepath}")
    print(f"✓ Final shape: {df.shape}")
    print(f"✓ Missing values: {df.isnull().sum().sum()}")
    print(f"✓ All features are numeric: {df.select_dtypes(include=[np.number]).shape[1] == df.shape[1]}")
    
    print("\n" + "=" * 60)
    print("DATA CLEANING COMPLETED SUCCESSFULLY!")
    print("=" * 60)
    
    return df

def main():
    """
    Main function to execute the entire data cleaning pipeline
    """
    print("\n" + "=" * 60)
    print("TITANIC DATA CLEANING & PREPROCESSING")
    print("AI & ML Internship — Elevate Labs")
    print("=" * 60)
    
    # Execute pipeline
    df = load_and_explore_data('data/train.csv')
    df = handle_missing_values(df)
    df = feature_engineering(df)
    df = encode_categorical_features(df)
    df = detect_and_remove_outliers(df)
    df = standardize_numerical_features(df)
    df = save_cleaned_data(df)
    
    print("\nCleaned dataset summary:")
    print(df.head())
    print("\nColumn names:", list(df.columns))
    
    return df

if __name__ == "__main__":
    df_cleaned = main()
