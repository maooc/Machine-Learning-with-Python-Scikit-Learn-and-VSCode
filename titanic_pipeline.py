"""
泰坦尼克号生存预测 - 使用 Scikit-Learn Pipeline 重构版本

核心改进:
1. 修复数据泄露问题: 先划分数据集,再进行插补和缩放
2. 全面使用 Pipeline 封装特征工程流程(包括删除无用列)
3. 使用 ColumnTransformer 统一管理数值型和类别型特征处理
4. 对整个 Pipeline 进行超参数调优
5. 端到端可扩展: 原始数据可直接输入 Pipeline
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression


class ColumnDropper(BaseEstimator, TransformerMixin):
    """
    自定义 Transformer: 删除指定列
    
    将删除无用列的操作封装进 Pipeline,实现端到端的特征工程
    """
    
    def __init__(self, columns_to_drop: list):
        self.columns_to_drop = columns_to_drop
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        return X.drop(columns=self.columns_to_drop, errors='ignore')


class FeatureSelector(BaseEstimator, TransformerMixin):
    """
    自定义 Transformer: 按列名选择特征
    
    用于从 DataFrame 中选择指定的数值型或类别型特征
    """
    
    def __init__(self, columns: list):
        self.columns = columns
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        return X[self.columns]


def build_preprocessor(numeric_features: list, categorical_features: list) -> ColumnTransformer:
    """
    构建 ColumnTransformer 预处理器
    
    数值管道: SimpleImputer(mean) -> StandardScaler
    类别管道: SimpleImputer(most_frequent) -> OneHotEncoder
    
    Args:
        numeric_features: 数值型特征列表
        categorical_features: 类别型特征列表
        
    Returns:
        ColumnTransformer 对象
    """
    # 数值型特征管道: 均值插补 + 标准化缩放
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='mean')),
        ('scaler', StandardScaler())
    ])
    
    # 类别型特征管道: 众数插补 + 独热编码
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    
    # 组合成 ColumnTransformer
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ],
        remainder='drop'
    )
    
    return preprocessor


def build_full_pipeline(columns_to_drop: list, numeric_features: list, 
                        categorical_features: list, model_type: str = 'logistic') -> Pipeline:
    """
    构建完整的端到端预测 Pipeline
    
    Pipeline 结构:
    1. ColumnDropper: 删除无用列
    2. ColumnTransformer: 数值管道 + 类别管道
    3. Classifier: 分类模型
    
    Args:
        columns_to_drop: 需要删除的列名列表
        numeric_features: 数值型特征列表
        categorical_features: 类别型特征列表
        model_type: 模型类型 ('logistic' 或 'random_forest')
        
    Returns:
        完整的 Pipeline 对象
    """
    # 构建预处理器
    preprocessor = build_preprocessor(numeric_features, categorical_features)
    
    # 选择分类器
    if model_type == 'logistic':
        classifier = LogisticRegression(max_iter=1000, random_state=42)
    else:
        classifier = RandomForestClassifier(random_state=42)
    
    # 构建完整 Pipeline: 删除无用列 -> 预处理 -> 分类
    pipeline = Pipeline(steps=[
        ('column_dropper', ColumnDropper(columns_to_drop)),
        ('preprocessor', preprocessor),
        ('classifier', classifier)
    ])
    
    return pipeline


def tune_hyperparameters(pipeline: Pipeline, X_train: pd.DataFrame, y_train: pd.Series, 
                         model_type: str = 'logistic') -> Pipeline:
    """
    对整个 Pipeline 进行超参数调优
    
    Args:
        pipeline: 待调优的 Pipeline
        X_train: 训练集特征
        y_train: 训练集标签
        model_type: 模型类型
        
    Returns:
        调优后的最佳 Pipeline
    """
    # 定义超参数搜索空间(注意参数名格式: 步骤名__参数名)
    if model_type == 'logistic':
        param_grid = {
            'preprocessor__num__imputer__strategy': ['mean', 'median'],
            'classifier__C': [0.01, 0.1, 1.0, 10.0],
            'classifier__solver': ['liblinear', 'lbfgs']
        }
    else:
        param_grid = {
            'preprocessor__num__imputer__strategy': ['mean', 'median'],
            'classifier__n_estimators': [50, 100, 200],
            'classifier__max_depth': [None, 10, 20],
            'classifier__min_samples_split': [2, 5]
        }
    
    # 使用 GridSearchCV 进行超参数调优
    grid_search = GridSearchCV(
        pipeline,
        param_grid,
        cv=5,
        scoring='accuracy',
        n_jobs=-1
    )
    
    grid_search.fit(X_train, y_train)
    
    print(f"最佳参数: {grid_search.best_params_}")
    print(f"最佳交叉验证分数: {grid_search.best_score_:.4f}")
    
    return grid_search.best_estimator_


def main():
    """主函数: 执行完整的数据处理、模型训练和评估流程"""
    
    # 设置随机种子保证可复现性
    np.random.seed(42)
    
    # ========== 1. 加载原始数据(保留所有列) ==========
    print("=" * 50)
    print("1. 加载原始数据(保留所有列)")
    print("=" * 50)
    
    df = pd.read_csv('titanic.csv')
    X = df.drop('Survived', axis=1)
    y = df['Survived']
    print(f"原始特征形状: {X.shape}")
    print(f"原始特征列: {list(X.columns)}")
    
    # ========== 2. 划分数据集(修复数据泄露问题) ==========
    print("\n" + "=" * 50)
    print("2. 划分训练集和测试集(在任何插补之前)")
    print("=" * 50)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"训练集大小: {X_train.shape[0]}")
    print(f"测试集大小: {X_test.shape[0]}")
    
    # ========== 3. 定义 Pipeline 配置 ==========
    print("\n" + "=" * 50)
    print("3. 定义 Pipeline 配置参数")
    print("=" * 50)
    
    # 需要删除的无用列(配置在 Pipeline 内部处理)
    columns_to_drop = ['Cabin', 'Name', 'Ticket', 'PassengerId']
    
    # 数值型和类别型特征(删除无用列后保留的特征)
    numeric_features = ['Age', 'Fare', 'SibSp', 'Parch']
    categorical_features = ['Sex', 'Embarked', 'Pclass']
    
    print(f"删除列: {columns_to_drop}")
    print(f"数值型特征: {numeric_features}")
    print(f"类别型特征: {categorical_features}")
    
    # ========== 4. 构建端到端 Pipeline ==========
    print("\n" + "=" * 50)
    print("4. 构建端到端 Pipeline")
    print("=" * 50)
    
    print("Pipeline 结构:")
    print("  Step 1: ColumnDropper (删除无用列)")
    print("  Step 2: ColumnTransformer")
    print("           - num: SimpleImputer -> StandardScaler")
    print("           - cat: SimpleImputer -> OneHotEncoder")
    print("  Step 3: Classifier")
    
    # ========== 5. 超参数调优 ==========
    print("\n" + "=" * 50)
    print("5. 构建完整 Pipeline 并进行超参数调优")
    print("=" * 50)
    
    # 逻辑回归模型
    pipeline_lr = build_full_pipeline(
        columns_to_drop, numeric_features, categorical_features, model_type='logistic'
    )
    print("\n--- 逻辑回归模型调优 ---")
    best_pipeline_lr = tune_hyperparameters(pipeline_lr, X_train, y_train, model_type='logistic')
    
    # 随机森林模型
    pipeline_rf = build_full_pipeline(
        columns_to_drop, numeric_features, categorical_features, model_type='random_forest'
    )
    print("\n--- 随机森林模型调优 ---")
    best_pipeline_rf = tune_hyperparameters(pipeline_rf, X_train, y_train, model_type='random_forest')
    
    # ========== 6. 在测试集上评估 ==========
    print("\n" + "=" * 50)
    print("6. 在测试集上评估模型")
    print("=" * 50)
    
    accuracy_lr = best_pipeline_lr.score(X_test, y_test)
    accuracy_rf = best_pipeline_rf.score(X_test, y_test)
    
    print(f"\n逻辑回归测试集准确率: {accuracy_lr:.4f} ({accuracy_lr*100:.2f}%)")
    print(f"随机森林测试集准确率: {accuracy_rf:.4f} ({accuracy_rf*100:.2f}%)")
    
    # 选择最佳模型
    if accuracy_lr >= accuracy_rf:
        best_model = best_pipeline_lr
        best_accuracy = accuracy_lr
        best_model_name = "逻辑回归"
    else:
        best_model = best_pipeline_rf
        best_accuracy = accuracy_rf
        best_model_name = "随机森林"
    
    print(f"\n最佳模型: {best_model_name}")
    print(f"最终测试集准确率: {best_accuracy:.4f} ({best_accuracy*100:.2f}%)")
    
    return best_model


if __name__ == "__main__":
    best_pipeline = main()
