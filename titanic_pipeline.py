"""
泰坦尼克号生存预测 - 完全端到端Pipeline重构版本
所有特征工程操作（包括丢弃无用列）均封装在Pipeline内部
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# ==================== 1. 数据加载与尽早划分（防止数据泄露） ====================
# 读取原始数据 - 保留所有列，包括'Cabin', 'Name', 'Ticket', 'PassengerId'
df = pd.read_csv('titanic.csv')

# 分离特征和目标 - X包含原始数据的所有列
X = df.drop(columns=['Survived'])
y = df['Survived']

# 核心要求1：在任何特征工程之前，尽早划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


# ==================== 2. 定义特征分组 ====================
# 需要处理的数值型特征（同时会被用于丢弃逻辑）
numeric_features = ['Age', 'Fare', 'SibSp', 'Parch']

# 需要处理的类别型特征（同时会被用于丢弃逻辑）
categorical_features = ['Sex', 'Embarked', 'Pclass']

# 约束1+约束2：需要丢弃的无用列 - 这些列将被ColumnTransformer自动丢弃
# 通过remainder='drop'实现：只保留在transformers中明确指定的列
columns_to_drop = ['Cabin', 'Name', 'Ticket', 'PassengerId']


# ==================== 3. 构建端到端ColumnTransformer ====================
# 核心要求3：所有预处理操作封装在ColumnTransformer内部

# 数值管道：缺失值填充(均值) -> 标准化缩放
numeric_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())
])

# 类别管道：缺失值填充(众数) -> 独热编码
categorical_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

# ColumnTransformer配置：
# - 只处理明确指定的数值和类别特征
# - remainder='drop' 自动丢弃所有未指定的列（包括Cabin, Name, Ticket, PassengerId）
# - 约束2：不修改原DataFrame，Pipeline内部完成所有转换
preprocessor = ColumnTransformer([
    ('num', numeric_pipeline, numeric_features),
    ('cat', categorical_pipeline, categorical_features)
], remainder='drop')  # 自动丢弃所有未指定的列


# ==================== 4. 构建完整Pipeline ====================
# 核心要求4：预处理器 + 分类器串联

pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(random_state=42))
])


# ==================== 5. Pipeline超参数调优 ====================
# 对整个Pipeline进行GridSearchCV

param_grid = {
    'preprocessor__num__imputer__strategy': ['mean', 'median'],
    'classifier__n_estimators': [50, 100, 200],
    'classifier__max_depth': [3, 5, 7, None],
    'classifier__min_samples_split': [2, 5, 10]
}

grid_search = GridSearchCV(
    pipeline,
    param_grid,
    cv=5,
    scoring='accuracy',
    n_jobs=-1,
    verbose=1
)

print("开始超参数调优...")
grid_search.fit(X_train, y_train)

print(f"\n最佳参数组合: {grid_search.best_params_}")
print(f"最佳交叉验证准确率: {grid_search.best_score_:.4f}")


# ==================== 6. 测试集评估 ====================
best_pipeline = grid_search.best_estimator_
y_pred = best_pipeline.predict(X_test)
test_accuracy = accuracy_score(y_test, y_pred)
print(f"\n测试集准确率: {test_accuracy:.4f}")


# ==================== 7. 验证Pipeline的端到端能力 ====================
print("\n" + "="*50)
print("验证：Pipeline可直接处理包含所有列的原始数据")
print("="*50)

# 模拟新数据：包含原始数据的所有列（包括应该被丢弃的列）
new_data = pd.DataFrame({
    'PassengerId': [892, 893],
    'Pclass': [3, 1],
    'Name': ['Kelly, Mr. James', 'Wilkes, Mrs. James'],
    'Sex': ['male', 'female'],
    'Age': [34.5, 47.0],
    'SibSp': [0, 1],
    'Parch': [0, 0],
    'Ticket': ['330911', '363272'],
    'Fare': [7.8292, 7.0000],
    'Cabin': [np.nan, 'C85'],
    'Embarked': ['Q', 'S']
})

print(f"\n新数据列: {list(new_data.columns)}")
predictions = best_pipeline.predict(new_data)
print(f"预测结果: {predictions}")
print("✓ Pipeline成功处理包含所有原始列的数据！")
