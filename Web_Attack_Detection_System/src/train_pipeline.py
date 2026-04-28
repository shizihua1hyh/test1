import os
import sys
import pandas as pd

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.log_parser import ApacheLogParser
from src.feature_extractor import FeatureExtractor
from src.preprocessing import DataPreprocessor
import config

def main():
    print("="*50)
    print("WEB异常访问行为检测系统 - 数据处理主流程")
    print("="*50)
    
    # 1. 解析并自动标注日志
    print("\n[步骤 1/5] 解析并自动标注日志...")
    parser = ApacheLogParser()
    df_labeled = parser.parse_and_label_file('apache_access.log')
    
    # 2. 数据清洗（在原始数据上清洗）
    print("\n[步骤 2/5] 数据清洗...")
    preprocessor = DataPreprocessor()
    df_clean = preprocessor.clean_data(df_labeled)
    
    # 3. 特征工程（提取7类特征）
    print("\n[步骤 3/5] 特征工程（提取7类特征）...")
    extractor = FeatureExtractor()
    X, y, feature_names = extractor.extract_all_features(df_clean)
    
    # 4. 处理不平衡与数据集划分
    print("\n[步骤 4/5] 处理不平衡数据与划分数据集...")
    
    # 处理不平衡（随机欠采样）
    X_balanced, y_balanced = preprocessor.handle_imbalance(X, y)
    
    # 划分数据集（7:2:1）
    X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.split_data(X_balanced, y_balanced)
    
    # 5. 保存数据
    print("\n[步骤 5/5] 保存处理后的数据...")
    preprocessor.save_processed_data(X_train, X_val, X_test, y_train, y_val, y_test, feature_names)
    
    # 保存特征名称
    feature_names_path = os.path.join(config.PROCESSED_DATA_DIR, 'feature_names.txt')
    with open(feature_names_path, 'w', encoding='utf-8') as f:
        for name in feature_names:
            f.write(f"{name}\n")
    
    print("\n" + "="*50)
    print("✅ 数据处理主流程全部完成！")
    print(f"✅ 训练数据已准备好，可以开始训练模型了。")
    print("="*50)

if __name__ == "__main__":
    main()