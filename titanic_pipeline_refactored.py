# 导入必要的库
import numpy as np
import pandas as pd

# 导入Scikit-Learn相关模块
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# 设置随机种子保证可复现性
np.random.seed(42)

# --------------------------
# 1. 读取数据
# --------------------------
df = pd.read_csv('titanic.csv')
print("原始数据形状:", df.shape)

# --------------------------
# 2. 尽早拆分训练集和测试集 (修复数据泄露问题)
# --------------------------
# 分离特征和目标变量
X = df.drop(['Survived'], axis=1)
y = df['Survived']

# 首先拆分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\n训练集样本数: {len(X_train)}, 测试集样本数: {len(X_test)}")

# --------------------------
# 3. 定义特征类型和预处理策略
# --------------------------
# 约束1: 丢弃无用列
drop_columns = ['Cabin', 'Name', 'Ticket', 'PassengerId']

# 数值型特征
numeric_features = ['Age', 'Fare', 'SibSp', 'Parch']

# 类别型特征
categorical_features = ['Sex', 'Embarked', 'Pclass']

# --------------------------
# 4. 构建数值管道和类别管道
# --------------------------
# 数值管道: 缺失值均值填充 + 标准化
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')),  # 均值填充缺失值
    ('scaler', StandardScaler())  # 标准化缩放
])

# 类别管道: 缺失值众数填充 + 独热编码
categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),  # 众数填充缺失值
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))  # 独热编码
])

# --------------------------
# 5. 使用ColumnTransformer整合所有特征转换
# --------------------------
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features),
        ('drop_cols', 'drop', drop_columns)
    ],
    remainder='drop'  # 丢弃其他未指定的列
)

# --------------------------
# 6. 构建完整的预测Pipeline (包含模型)
# --------------------------
full_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),  # 特征工程
    ('classifier', LogisticRegression(max_iter=1000, random_state=42))  # 分类模型
])

# --------------------------
# 7. 对整个Pipeline进行超参数调优
# --------------------------
# 定义超参数搜索空间 (注意参数名的前缀)
param_grid = {
    # 数值管道参数
    'preprocessor__num__imputer__strategy': ['mean', 'median'],
    
    # 模型参数
    'classifier__C': [0.001, 0.01, 0.1, 1, 10, 100],
    'classifier__solver': ['liblinear', 'lbfgs']
}

# 使用GridSearchCV进行超参数搜索
grid_search = GridSearchCV(
    full_pipeline,
    param_grid,
    cv=5,
    scoring='accuracy',
    n_jobs=-1,
    verbose=1
)

# 训练（注意：只使用训练集！）
print("\n开始超参数搜索...")
grid_search.fit(X_train, y_train)

# 打印最佳参数和交叉验证分数
print(f"\n最佳参数: {grid_search.best_params_}")
print(f"最佳交叉验证准确率: {grid_search.best_score_:.4f}")

# --------------------------
# 8. 在测试集上评估最终模型
# --------------------------
# 使用最佳模型在测试集上预测
y_pred = grid_search.predict(X_test)
test_accuracy = accuracy_score(y_test, y_pred)

print(f"\n测试集准确率: {test_accuracy:.4f}")

# --------------------------
# 9. 可选: 保存最佳模型
# --------------------------
import joblib
joblib.dump(grid_search.best_estimator_, 'titanic_best_pipeline.joblib')
print("\n最佳模型已保存到 titanic_best_pipeline.joblib")
