import pandas as pd
import numpy as np
import os
import sys
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from imblearn.under_sampling import RandomUnderSampler

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

class DataPreprocessor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        
    def clean_data(self, df):
        """
        数据清洗：过滤无效日志、去重、修正异常值
        严格对应开题报告要求
        """
        print("开始数据清洗...")
        initial_count = len(df)
        
        # 1. 过滤缺失核心字段的日志（如果这些列存在的话）
        required_cols = ['ip', 'url', 'method', 'status']
        existing_cols = [col for col in required_cols if col in df.columns]
        if existing_cols:
            df = df.dropna(subset=existing_cols).copy()
        
        # 2. 去重：按 IP+URL 分组，删除1分钟内重复刷新的请求（开题报告要求）
        if 'time' in df.columns:
            # 简单去重：完全相同的IP+URL只保留第一条
            df = df.drop_duplicates(subset=['ip', 'url'], keep='first')
        
        # 3. 修正异常值：确保status是数字
        df['status'] = pd.to_numeric(df['status'], errors='coerce').fillna(200)
        
        print(f"清洗完成：从 {initial_count} 条减少到 {len(df)} 条")
        return df

    def handle_imbalance(self, X, y):
        """
        不平衡数据处理：使用随机欠采样（开题报告明确要求）
        """
        print("\n处理数据不平衡...")
        print(f"欠采样前 - 正常样本: {sum(y==0)}, 异常样本: {sum(y==1)}")
        
        rus = RandomUnderSampler(
            random_state=config.PREPROCESSING['random_state']
        )
        X_resampled, y_resampled = rus.fit_resample(X, y)
        
        print(f"欠采样后 - 正常样本: {sum(y_resampled==0)}, 异常样本: {sum(y_resampled==1)}")
        return X_resampled, y_resampled

    def split_data(self, X, y):
        """
        数据集划分：7:2:1 划分训练集、验证集、测试集（开题报告要求）
        """
        print("\n划分数据集...")
        train_size = config.PREPROCESSING['train_size']
        val_size = config.PREPROCESSING['val_size']
        test_size = config.PREPROCESSING['test_size']
        random_state = config.PREPROCESSING['random_state']
        
        # 先划分训练集和剩余部分
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, train_size=train_size, random_state=random_state, stratify=y
        )
        
        # 再划分验证集和测试集
        val_ratio = val_size / (val_size + test_size)
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, train_size=val_ratio, random_state=random_state, stratify=y_temp
        )
        
        print(f"训练集: {len(X_train)}, 验证集: {len(X_val)}, 测试集: {len(X_test)}")
        return X_train, X_val, X_test, y_train, y_val, y_test

    def save_processed_data(self, X_train, X_val, X_test, y_train, y_val, y_test, feature_names):
        """保存处理后的数据"""
        # 合并特征和标签
        train_df = pd.DataFrame(X_train, columns=feature_names)
        train_df['label'] = y_train
        
        val_df = pd.DataFrame(X_val, columns=feature_names)
        val_df['label'] = y_val
        
        test_df = pd.DataFrame(X_test, columns=feature_names)
        test_df['label'] = y_test
        
        # 保存
        train_df.to_csv(os.path.join(config.PROCESSED_DATA_DIR, 'train.csv'), index=False)
        val_df.to_csv(os.path.join(config.PROCESSED_DATA_DIR, 'val.csv'), index=False)
        test_df.to_csv(os.path.join(config.PROCESSED_DATA_DIR, 'test.csv'), index=False)
        
        print("\n处理后的数据已保存到 data/processed/ 文件夹")

# 简单的测试入口
if __name__ == "__main__":
    print("数据预处理模块加载成功。")
    print("此模块将在特征工程完成后配合使用。")