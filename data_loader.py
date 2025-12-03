import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


def load_tensile_data(data_path=None):
    """
    加载拉伸试验PDMS数据集

    返回：训练集/测试集（X_train, X_test, y_train, y_test）、预处理流水线
    """
    # 读取数据（若未指定路径，默认读取当前目录）
    if data_path is None:
        data_path = "./tensile_strength.csv"

    df = pd.read_csv(data_path)

    # 数据探索与清洗（基础处理）
    print("原始数据形状：", df.shape)
    print("\n数据列名：", df.columns.tolist())
    print("\n数据前5行：")
    print(df.head())

    # 筛选核心特征（样品形状相关+中心点坐标+目标变量）
    # 数据集字段说明：
    # - shape: 样品形状（圆形、方形、矩形）
    # - length: 样品长度（mm）
    # - width: 样品宽度（mm）
    # - thickness: 样品厚度（mm）
    # - center_x: 中心点X坐标（mm）
    # - center_y: 中心点Y坐标（mm）
    # - tensile_strength: 断裂拉伸率（MPa，目标变量）
    features = ["shape", "length", "width", "thickness", "center_x", "center_y"]
    target = "tensile_strength"

    # 检查缺失值
    print("\n缺失值统计：")
    print(df[features + [target]].isnull().sum())
    df = df[features + [target]].dropna()  # 删除缺失值

    # 特征工程：新增形状衍生特征
    df["aspect_ratio"] = df["length"] / df["width"]  # 长宽比（形状特征）
    df["area"] = df["length"] * df["width"]  # 样品横截面积（形状特征）
    df["center_distance"] = np.sqrt(df["center_x"] ** 2 + df["center_y"] ** 2)  # 中心点到原点距离

    # 更新特征列表（加入衍生特征）
    features = ["shape", "length", "width", "thickness", "center_x", "center_y", "aspect_ratio", "area",
                "center_distance"]

    # 划分特征和目标变量
    X = df[features]
    y = df[target]

    # 划分训练集/测试集（8:2）
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 定义预处理流水线（数值特征标准化，类别特征独热编码）
    numeric_features = ["length", "width", "thickness", "center_x", "center_y", "aspect_ratio", "area",
                        "center_distance"]
    categorical_features = ["shape"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(drop="first"), categorical_features)
        ]
    )

    # 应用预处理（仅拟合训练集，避免数据泄露）
    preprocessor.fit(X_train)

    # 转换数据
    X_train_processed = preprocessor.transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    # 获取处理后的特征名（用于后续分析）
    cat_feature_names = preprocessor.named_transformers_["cat"].get_feature_names_out(categorical_features)
    feature_names = numeric_features + cat_feature_names.tolist()

    print(f"\n处理后训练集形状：{X_train_processed.shape}，测试集形状：{X_test_processed.shape}")
    print(f"处理后特征名：{feature_names}")

    return X_train_processed, X_test_processed, y_train, y_test, preprocessor, feature_names


if __name__ == "__main__":
    # 测试数据加载
    X_train, X_test, y_train, y_test, preprocessor, feature_names = load_tensile_data()
    print(f"目标变量（断裂拉伸率）统计：\n{y_train.describe()}")