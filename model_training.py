import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from data_loader import load_tensile_data
from data_loader import *




def train_models(X_train, X_test, y_train, y_test, feature_names):
    """训练两个基础模型：线性回归（解释性强）、随机森林（预测精度高）"""
    # 1. 线性回归模型（基础模型，便于解释特征关系）
    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)

    # 2. 随机森林回归（集成模型，提升预测精度）
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)

    # 预测
    y_pred_lr = lr_model.predict(X_test)
    y_pred_rf = rf_model.predict(X_test)

    # 评估模型性能
    evaluate_model(y_test, y_pred_lr, "线性回归")
    evaluate_model(y_test, y_pred_rf, "随机森林回归")

    # 特征重要性分析
    analyze_feature_importance(lr_model, rf_model, feature_names)

    # 可视化预测结果
    visualize_predictions(y_test, y_pred_lr, y_pred_rf)

    return lr_model, rf_model


def evaluate_model(y_true, y_pred, model_name):
    """评估回归模型性能（MSE、MAE、R²）"""
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)

    print(f"\n{model_name} 性能指标：")
    print(f"均方误差（MSE）：{mse:.4f}")
    print(f"均方根误差（RMSE）：{rmse:.4f}")
    print(f"平均绝对误差（MAE）：{mae:.4f}")
    print(f"决定系数（R²）：{r2:.4f}")


def analyze_feature_importance(lr_model, rf_model, feature_names):
    """分析特征重要性（线性回归系数、随机森林特征重要性）"""
    # 线性回归系数（绝对值越大，影响越大）
    lr_coef = np.abs(lr_model.coef_)
    lr_importance = pd.DataFrame({
        "feature": feature_names,
        "importance": lr_coef / np.sum(lr_coef)  # 归一化
    }).sort_values("importance", ascending=False)

    # 随机森林特征重要性
    rf_importance = pd.DataFrame({
        "feature": feature_names,
        "importance": rf_model.feature_importances_
    }).sort_values("importance", ascending=False)

    print("\n=== 特征重要性分析 ===")
    print(f"\n线性回归特征重要性（前5）：")
    print(lr_importance.head())

    print(f"\n随机森林特征重要性（前5）：")
    print(rf_importance.head())

    # 可视化特征重要性
    plt.figure(figsize=(12, 5))

    # 线性回归
    plt.subplot(1, 2, 1)
    plt.barh(lr_importance["feature"][:5], lr_importance["importance"][:5])
    plt.xlabel("归一化系数")
    plt.title("线性回归 - 前5重要特征")
    plt.gca().invert_yaxis()

    # 随机森林
    plt.subplot(1, 2, 2)
    plt.barh(rf_importance["feature"][:5], rf_importance["importance"][:5])
    plt.xlabel("特征重要性分数")
    plt.title("随机森林 - 前5重要特征")
    plt.gca().invert_yaxis()

    plt.tight_layout()
    plt.savefig("feature_importance.png")
    plt.show()


def visualize_predictions(y_true, y_pred_lr, y_pred_rf):
    """可视化预测结果（真实值vs预测值）"""
    plt.figure(figsize=(12, 5))

    # 线性回归
    plt.subplot(1, 2, 1)
    plt.scatter(y_true, y_pred_lr, alpha=0.5)
    plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], "r--")
    plt.xlabel("真实断裂拉伸率（MPa）")
    plt.ylabel("预测断裂拉伸率（MPa）")
    plt.title("线性回归：真实值 vs 预测值")
    plt.grid(True, alpha=0.3)

    # 随机森林
    plt.subplot(1, 2, 2)
    plt.scatter(y_true, y_pred_rf, alpha=0.5, color="orange")
    plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], "r--")
    plt.xlabel("真实断裂拉伸率（MPa）")
    plt.ylabel("预测断裂拉伸率（MPa）")
    plt.title("随机森林：真实值 vs 预测值")
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("prediction_results.png")
    plt.show()


if __name__ == "__main__":
    # 加载数据
    X_train, X_test, y_train, y_test, preprocessor, feature_names = load_tensile_data()

    # 训练模型
    lr_model, rf_model = train_models(X_train, X_test, y_train, y_test, feature_names)

    # 保存模型（可选）
    import joblib

    joblib.dump(lr_model, "linear_regression_model.pkl")
    joblib.dump(rf_model, "random_forest_model.pkl")
    joblib.dump(preprocessor, "preprocessor.pkl")
    print("\n模型已保存：linear_regression_model.pkl、random_forest_model.pkl、preprocessor.pkl")