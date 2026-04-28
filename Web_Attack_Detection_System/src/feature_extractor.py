import re
import pandas as pd
import numpy as np
from scipy.stats import entropy
from urllib.parse import urlparse, parse_qs
import os
import sys

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

class FeatureExtractor:
    def __init__(self):
        self.attack_keywords = config.FEATURES['attack_keywords']
        self.email_pattern = re.compile(config.FEATURES['email_pattern'])
        
    def extract_all_features(self, df):
        """
        提取所有7类特征（严格对应开题报告）
        """
        print("开始特征工程...")
        print("正在提取第1类：长度特征...")
        df = self._extract_length_features(df)
        
        print("正在提取第2类：字符分布特征...")
        df = self._extract_char_features(df)
        
        print("正在提取第3类：熵值特征...")
        df = self._extract_entropy_features(df)
        
        print("正在提取第4类：会话级特征...")
        df = self._extract_session_features(df)
        
        print("正在提取第5类：时序特征...")
        df = self._extract_time_features(df)
        
        print("正在提取第6类：危险模式匹配特征...")
        df = self._extract_pattern_features(df)
        
        print("正在提取第7类：结构化异常特征...")
        df = self._extract_structural_features(df)
        
        print("特征工程完成！")
        
        # 分离特征矩阵和标签
        feature_cols = [col for col in df.columns if col not in ['ip', 'time', 'method', 'url', 'protocol', 'status', 'size', 'user_agent', 'label', 'body', 'full_request']]
        X = df[feature_cols].fillna(0).values
        y = df['label'].values if 'label' in df.columns else None
        
        return X, y, feature_cols

    # ================= 1. 长度特征 =================
    def _extract_length_features(self, df):
        """URL总长、参数值长度"""
        df['url_length'] = df['url'].apply(lambda x: len(str(x)))
        
        def get_param_length(url):
            parsed = urlparse(url)
            params = parse_qs(parsed.query)
            if not params:
                return 0
            total_len = sum(len(str(v[0])) for v in params.values())
            return total_len
            
        df['param_value_length'] = df['url'].apply(get_param_length)
        return df

    # ================= 2. 字符分布特征 =================
    def _extract_char_features(self, df):
        """特殊字符占比、攻击关键字布尔标识"""
        special_chars = ['<', '>', '"', '\'', ';', '|', '&', '$', '#', '(', ')', '..', '%']
        
        def count_special_chars(url):
            url_lower = str(url).lower()
            count = sum(url_lower.count(c) for c in special_chars)
            return count / (len(url_lower) + 1)  # 占比
        
        df['special_char_ratio'] = df['url'].apply(count_special_chars)
        
        # 攻击关键字布尔标识（开题报告要求10+个）
        for keyword in self.attack_keywords:
                    # 彻底清理特殊字符
            clean_keyword = re.sub(r'[^a-zA-Z0-9]', '_', keyword)
            col_name = f'has_{clean_keyword}'
            df[col_name] = df['url'].apply(lambda x: 1 if keyword.lower() in str(x).lower() else 0)
        
        return df

    # ================= 3. 熵值特征 =================
    def _extract_entropy_features(self, df):
        """计算参数值的信息熵"""
        def calculate_entropy(url):
            parsed = urlparse(url)
            params = parse_qs(parsed.query)
            if not params:
                return 0.0
            
            # 取第一个参数值计算熵
            param_value = str(list(params.values())[0][0])
            if len(param_value) == 0:
                return 0.0
                
            # 计算字符频率
            prob = [float(param_value.count(c)) / len(param_value) for c in dict.fromkeys(list(param_value))]
            return entropy(prob)
            
        df['param_entropy'] = df['url'].apply(calculate_entropy)
        return df

    # ================= 4. 会话级特征 =================
    def _extract_session_features(self, df):
        """按IP分组，5分钟会话窗口（简化版）"""
        # 由于时间解析较复杂，这里先实现简化版：按IP统计请求总数
        ip_counts = df['ip'].value_counts().to_dict()
        df['ip_request_count'] = df['ip'].map(ip_counts)
        
        # 统计该IP的GET/POST比例
        def get_method_ratio(ip):
            ip_df = df[df['ip'] == ip]
            total = len(ip_df)
            if total == 0:
                return 0.5
            get_count = len(ip_df[ip_df['method'] == 'GET'])
            return get_count / total
            
        df['ip_get_ratio'] = df['ip'].apply(get_method_ratio)
        return df

    # ================= 5. 时序特征 =================
    def _extract_time_features(self, df):
        """1分钟滑动窗口请求速率（简化版）"""
        # 简化实现：直接使用IP请求总数作为速率特征
        if 'ip_request_count' not in df.columns:
            ip_counts = df['ip'].value_counts().to_dict()
            df['request_rate'] = df['ip'].map(ip_counts)
        else:
            df['request_rate'] = df['ip_request_count']
        return df

    # ================= 6. 危险模式匹配特征 =================
    def _extract_pattern_features(self, df):
        """正则表达式匹配核心攻击模式"""
        # SQL注入模式
        sql_pattern = re.compile(r'(union.*select|select.*from|insert.*into|drop.*table|or\s+1=1)', re.IGNORECASE)
        df['has_sql_pattern'] = df['url'].apply(lambda x: 1 if sql_pattern.search(str(x)) else 0)
        
        # XSS模式
        xss_pattern = re.compile(r'(<script|alert\(|onerror=|onload=)', re.IGNORECASE)
        df['has_xss_pattern'] = df['url'].apply(lambda x: 1 if xss_pattern.search(str(x)) else 0)
        
        # 路径遍历模式
        path_traversal_pattern = re.compile(r'\.\./|\.\.\\')
        df['has_path_traversal'] = df['url'].apply(lambda x: 1 if path_traversal_pattern.search(str(x)) else 0)
        
        return df

    # ================= 7. 结构化异常特征 =================
    def _extract_structural_features(self, df):
        """核心参数格式校验"""
        def check_structural_anomaly(url):
            parsed = urlparse(url)
            params = parse_qs(parsed.query)
            
            anomaly_score = 0
            for param_name, param_values in params.items():
                param_name_lower = param_name.lower()
                param_value = str(param_values[0])
                
                # 检查ID类参数是否为数字
                if any(id_key in param_name_lower for id_key in ['id', 'uid', 'userid']):
                    if not param_value.isdigit():
                        anomaly_score += 1
                
                # 检查邮箱格式
                if 'email' in param_name_lower:
                    if not self.email_pattern.match(param_value):
                        anomaly_score += 1
            
            return anomaly_score
            
        df['structural_anomaly_score'] = df['url'].apply(check_structural_anomaly)
        return df

    def get_text_corpus(self, df):
        """
        获取纯文本语料库（用于TextCNN训练）
        返回URL列表
        """
        return df['url'].fillna('').astype(str).tolist()

# 测试入口
if __name__ == "__main__":
    print("特征工程模块加载成功。")
    print("包含7类特征：长度、字符分布、熵值、会话级、时序、模式匹配、结构化异常。")