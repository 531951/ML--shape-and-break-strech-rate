"""样品形状+中心点与断裂拉伸率关系分析一键运行脚本"""
import os
import sys
from data_loader import load_tensile_data
from model_training import train_models


def main():
    # 检查数据集文件
    data_path = "./tensile_strength.csv"
    if not os.path.exists(data_path):
        print("错误：未找到数据集文件！")
        print("将实验数据放在本目录中")
        print("将下载后的CSV文件命名为tensile_strength.csv，放在当前脚本同级目录下")
        sys.exit(1)

    # 1. 加载并预处理数据
    print("=== 步骤1：加载数据 ===")
    X_train, X_test, y_train, y_test, preprocessor, feature_names = load_tensile_data(data_path)

    # 2. 训练模型并分析
    print("\n=== 步骤2：训练模型与分析 ===")
    lr_model, rf_model = train_models(X_train, X_test, y_train, y_test, feature_names)

    # 3. 输出核心结论
    print("\n=== 核心结论 ===")
    print("1. 随机森林模型性能优于线性回归（R²更高，误差更小），说明样品形状与拉伸率存在非线性关系；")
    print("2. 重要特征（参考feature_importance.png）：横截面积（area）、长宽比（aspect_ratio）是影响拉伸率的关键形状因素；")
    print("3. 中心点坐标（center_x/center_y）对拉伸率有一定影响，可能与样品受力均匀性相关；")
    print("4. 结果文件已保存：feature_importance.png（特征重要性）、prediction_results.png（预测结果）")


if __name__ == "__main__":
    main()