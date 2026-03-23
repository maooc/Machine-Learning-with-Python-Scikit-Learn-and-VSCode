# 导入必要的库
import numpy as np
import pandas as pd

# 导入Scikit-Learn相关模块
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

# 设置随机种子保证可复现性
np.random.seed(42)

def create_family_size_feature(X):
    """创建家庭人数特征 (SibSp + Parch + 1)"""
    X = X.copy()
    X['FamilySize'] = X['SibSp'] + X['Parch'] + 1
    return X[['FamilySize']]

def create_is_alone_feature(X):
    """创建是否独自一人特征"""
    X = X.copy()
    X['IsAlone'] = (X['SibSp'] + X['Parch'] == 0).astype(int)
    return X[['IsAlone']]

def main():
    # --------------------------
    # 1. 读取数据
    # --------------------------
    df = pd.read_csv('titanic.csv')
    print("="*60)
    print("泰坦尼克号生存预测 - Pipeline 重构版本")
    print("="*60)
    print(f"原始数据形状:", df.shape)

    # --------------------------
    # 2. 尽早拆分训练集和测试集 (修复数据泄露问题)
    # --------------------------
    X = df.drop(['Survived'], axis=1)
    y = df['Survived']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\n训练集样本数: {len(X_train)}, 测试集样本数: {len(X_test)}")

    # --------------------------
    # 3. 定义特征类型
    # --------------------------
    # 原始数值特征
    numeric_features = ['Age', 'Fare', 'SibSp', 'Parch']
    # 类别特征
    categorical_features = ['Sex', 'Embarked', 'Pclass']
    # 需要丢弃的列
    drop_columns = ['Cabin', 'Name', 'Ticket', 'PassengerId']

    # --------------------------
    # 4. 构建各子管道
    # --------------------------
    # 4.1 原始数值管道
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='mean')),
        ('scaler', StandardScaler())
    ])

    # 4.2 类别管道
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    # 4.3 自定义特征工程管道 (可选)
    family_size_transformer = Pipeline(steps=[
        ('family_size', FunctionTransformer(create_family_size_feature, validate=False)),
        ('scaler', StandardScaler())
    ])

    is_alone_transformer = Pipeline(steps=[
        ('is_alone', FunctionTransformer(create_is_alone_feature, validate=False))
    ])

    # --------------------------
    # 5. ColumnTransformer整合所有转换
    # --------------------------
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features),
            ('family', family_size_transformer, ['SibSp', 'Parch']),
            ('alone', is_alone_transformer, ['SibSp', 'Parch']),
            ('drop_cols', 'drop', drop_columns)
        ],
        remainder='drop'
    )

    # --------------------------
    # 6. 定义多个模型Pipeline
    # --------------------------
    # 6.1 Logistic Regression Pipeline
    lr_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', LogisticRegression(max_iter=1000, random_state=42))
    ])

    # 6.2 Random Forest Pipeline
    rf_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(random_state=42))
    ])

    # --------------------------
    # 7. 超参数调优 - Logistic Regression
    # --------------------------
    print("\n" + "="*60)
    print("训练 Logistic Regression 模型")
    print("="*60)

    lr_param_grid = {
        'preprocessor__num__imputer__strategy': ['mean', 'median'],
        'classifier__C': [0.001, 0.01, 0.1, 1, 10, 100],
        'classifier__solver': ['liblinear', 'lbfgs']
    }

    lr_grid = GridSearchCV(
        lr_pipeline, lr_param_grid, cv=5, scoring='accuracy', n_jobs=-1, verbose=1)
    lr_grid.fit(X_train, y_train)

    print(f"\n最佳参数: {lr_grid.best_params_}")
    print(f"交叉验证准确率: {lr_grid.best_score_:.4f}")

    # 测试集评估
    lr_pred = lr_grid.predict(X_test)
    print(f"Logistic Regression 测试集准确率: {accuracy_score(y_test, lr_pred):.4f}")

    # --------------------------
    # 8. 超参数调优 - Random Forest
    # --------------------------
    print("\n" + "="*60)
    print("训练 Random Forest 模型")
    print("="*60)

    rf_param_dist = {
        'preprocessor__num__imputer__strategy': ['mean', 'median'],
        'classifier__n_estimators': [50, 100, 200],
        'classifier__max_depth': [None, 5, 10, 20],
        'classifier__min_samples_split': [2, 5, 10],
        'classifier__min_samples_leaf': [1, 2, 4]
    }

    rf_random = RandomizedSearchCV(
        rf_pipeline, rf_param_dist, n_iter=20, cv=5, 
        scoring='accuracy', n_jobs=-1, verbose=1, random_state=42)
    rf_random.fit(X_train, y_train)

    print(f"\n最佳参数: {rf_random.best_params_}")
    print(f"交叉验证准确率: {rf_random.best_score_:.4f}")

    # 测试集评估
    rf_pred = rf_random.predict(X_test)
    rf_accuracy = accuracy_score(y_test, rf_pred)
    print(f"Random Forest 测试集准确率: {rf_accuracy:.4f}")

    # --------------------------
    # 9. 保存最佳模型
    # --------------------------
    print("\n" + "="*60)
    print("模型性能总结")
    print("="*60)
    print(f"Logistic Regression 测试集准确率: {accuracy_score(y_test, lr_pred):.4f}")
    print(f"Random Forest 测试集准确率: {rf_accuracy:.4f}")

    # 选择更好的模型保存
    if rf_accuracy > accuracy_score(y_test, lr_pred):
        best_model = rf_random.best_estimator_
        print("\nRandom Forest 表现更优，已保存！")
    else:
        best_model = lr_grid.best_estimator_
        print("\nLogistic Regression 表现更优，已保存！")

    joblib.dump(best_model, 'titanic_best_model.joblib')
    print("最佳模型已保存到 titanic_best_model.joblib")

    # 打印分类报告
    print("\n" + "="*60)
    print("最佳模型分类报告")
    print("="*60)
    best_pred = best_model.predict(X_test)
    print(classification_report(y_test, best_pred))

if __name__ == "__main__":
    main()
