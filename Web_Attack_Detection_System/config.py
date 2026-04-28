import os

# ================= 全局路径配置（自动适配你的电脑，无需修改） =================
# 获取项目根目录的绝对路径
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 数据相关路径
DATA_DIR = os.path.join(BASE_DIR, 'data')
RAW_DATA_DIR = os.path.join(DATA_DIR, 'raw')       # 存放原始Apache日志
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, 'processed') # 存放处理后的CSV
MODEL_DIR = os.path.join(DATA_DIR, 'models')       # 存放训练好的模型文件

# 静态文件路径
STATIC_DIR = os.path.join(BASE_DIR, 'static')
IMAGE_DIR = os.path.join(STATIC_DIR, 'images')     # 存放生成的图表

# ================= 数据预处理参数 =================
PREPROCESSING = {
    'dedup_window_seconds': 60,      # 去重时间窗口：1分钟内相同IP+URL只保留一条
    'train_size': 0.7,                # 训练集比例
    'val_size': 0.2,                  # 验证集比例
    'test_size': 0.1,                 # 测试集比例
    'random_state': 42                # 随机种子，保证结果可复现
}

# ================= 特征工程参数（严格对应你的开题报告） =================
FEATURES = {
    # 2. 字符分布特征：核心攻击关键字列表（开题报告要求10+个）
    'attack_keywords': [
        'select', 'union', 'insert', 'delete', 'update', 'drop', 
        'script', 'alert', 'onerror', 'onload', 'eval', 'document',
        '../', '..\\', '/etc/', 'c:\\windows'
    ],
    # 4. 会话级特征
    'session_window_minutes': 5,      # 会话窗口：5分钟
    # 5. 时序特征
    'time_window_seconds': 60,        # 滑动窗口：1分钟
    # 7. 结构化异常特征：核心参数校验规则
    'structured_params': ['id', 'userid', 'uid', 'email'],
    'email_pattern': r'^[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+$'
}

# ================= 模型训练参数 =================
MODELS = {
    'lightgbm': {
        'n_estimators': 100,          # 树的数量
        'max_depth': 6,                # 树的最大深度
        'learning_rate': 0.1,
        'objective': 'binary',
        'metric': 'auc'
    },
    'textcnn': {
        'max_len': 200,                # 最大序列长度
        'embedding_dim': 64,
        'epochs': 10,
        'batch_size': 32
    }
}

# ================= Flask Web应用配置 =================
FLASK = {
    'host': '127.0.0.1',
    'port': 5000,
    'debug': True                     # 开发阶段开启调试模式
}