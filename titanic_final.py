# ===================== 导入必要库 =====================
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib

# ===================== 1. 读取数据 =====================
df = pd.read_csv('titanic.csv')

# ===================== 2. 尽早拆分数据（修复数据泄露） =====================
# 必须在任何预处理前拆分！
X = df.drop(['Survived'], axis=1)
y = df['Survived']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ===================== 3. 定义特征分组 =====================
# 约束1: 丢弃无用列
drop_cols = ['Cabin', 'Name', 'Ticket', 'PassengerId']

# 数值特征：均值填充 + 标准化
numeric_features = ['Age', 'Fare', 'SibSp', 'Parch']

# 类别特征：众数填充 + 独热编码
categorical_features = ['Sex', 'Embarked', 'Pclass']

# ===================== 4. 构建管道 =====================
# 数值管道
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')),   # 均值填充缺失值
    ('scaler', StandardScaler())                   # 标准化
])

# 类别管道
categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),  # 众数填充
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))  # 独热编码
])

# ColumnTransformer：整合所有转换
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features),
        ('drop', 'drop', drop_cols)
    ])

# 完整Pipeline：特征工程 + 模型
full_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(max_iter=1000, random_state=42))
])

# ===================== 5. 超参数调优（对整个Pipeline） =====================
param_grid = {
    'preprocessor__num__imputer__strategy': ['mean', 'median'],  # 特征工程参数
    'classifier__C': [0.001, 0.01, 0.1, 1, 10],                 # 模型参数
    'classifier__solver': ['liblinear', 'lbfgs']
}

# GridSearchCV作用于整个Pipeline
grid_search = GridSearchCV(
    full_pipeline, param_grid, cv=5, scoring='accuracy', n_jobs=-1, verbose=1)
grid_search.fit(X_train, y_train)

# ===================== 6. 测试集评估 =====================
y_pred = grid_search.predict(X_test)
test_acc = accuracy_score(y_test, y_pred)

# ===================== 输出结果 =====================
print(f"\n{'='*50}")
print(f"最佳交叉验证准确率: {grid_search.best_score_:.4f}")
print(f"测试集准确率: {test_acc:.4f}")
print(f"最佳参数: {grid_search.best_params_}")
print(f"{'='*50}")

# 保存最佳Pipeline模型
joblib.dump(grid_search.best_estimator_, 'titanic_final_pipeline.joblib')
print("\n最佳Pipeline模型已保存！")
