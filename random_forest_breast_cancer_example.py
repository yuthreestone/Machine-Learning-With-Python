from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.model_selection import train_test_split


def main() -> None:
    # 1) 加载 scikit-learn 内置乳腺癌数据集
    data = load_breast_cancer()
    X, y = data.data, data.target

    # 2) 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    # 3) 构建并训练随机森林分类模型
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    # 4) 预测与评估
    y_pred = model.predict(X_test)

    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=data.target_names))

    # 5) 查看前 10 个特征重要性
    importances = model.feature_importances_
    top10_idx = importances.argsort()[::-1][:10]

    print("Top 10 Important Features:")
    for i in top10_idx:
        print(f"{data.feature_names[i]}: {importances[i]:.4f}")


if __name__ == "__main__":
    main()
