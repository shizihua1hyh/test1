import re
import pandas as pd
import os
import sys
from urllib.parse import unquote

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

class ApacheLogParser:
    def __init__(self):
        # 标准 Apache 访问日志格式正则（包含User-Agent等完整字段）
        self.pattern = re.compile(
            r'(?P<ip>\S+) \S+ \S+ \[(?P<time>[^\]]+)\] '
            r'"(?P<method>\S+) (?P<url>\S+) (?P<protocol>\S+)" '
            r'(?P<status>\d+) (?P<size>\S+) "[^"]*" "(?P<user_agent>[^"]*)"'
        )
        
        # 从config中加载攻击关键字列表
        self.attack_keywords = config.FEATURES['attack_keywords']

    def parse_line(self, line):
        """解析单行日志"""
        match = self.pattern.match(line)
        if match:
            return match.groupdict()
        return None

    def _auto_label(self, row):
        """
        核心自动标注逻辑（基于开题报告的特征）
        返回 1（异常） 或 0（正常）
        """
        url = unquote(row['url']).lower()  # URL解码并转小写
        
        # 1. 检查是否包含攻击关键字（开题报告核心特征）
        for keyword in self.attack_keywords:
            if keyword.lower() in url:
                return 1
        
        # 2. 检查状态码（404/403通常与扫描或攻击相关）
        status = int(row['status'])
        if status in [404, 403, 500]:
            # 只有当URL看起来可疑时才标记（避免误杀正常的404）
            suspicious_extensions = ['.php', '.asp', '.jsp', '.env', '.git']
            if any(ext in url for ext in suspicious_extensions):
                return 1
        
        # 3. 默认标记为正常
        return 0

    def parse_and_label_file(self, filename):
        """
        解析日志文件并自动标注
        :param filename: 日志文件名（放在 data/raw 目录下）
        :return: 带标签的 DataFrame
        """
        filepath = os.path.join(config.RAW_DATA_DIR, filename)
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"未找到日志文件: {filepath}")

        print(f"正在解析并自动标注日志文件: {filename} ...")
        data = []
        with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
            for line in f:
                parsed = self.parse_line(line)
                if parsed:
                    data.append(parsed)

        df = pd.DataFrame(data)
        
        # 数据类型转换
        if 'status' in df.columns:
            df['status'] = pd.to_numeric(df['status'], errors='coerce')
        
        # 应用自动标注
        print("正在应用自动标注算法...")
        df['label'] = df.apply(self._auto_label, axis=1)
        
        # 统计结果
        normal_count = len(df[df['label'] == 0])
        attack_count = len(df[df['label'] == 1])
        print(f"\n===== 自动标注完成 =====")
        print(f"总日志数: {len(df)}")
        print(f"正常请求 (Label 0): {normal_count}")
        print(f"异常请求 (Label 1): {attack_count}")
        print(f"异常占比: {attack_count/len(df)*100:.2f}%")
        
        # 保存中间结果
        output_path = os.path.join(config.PROCESSED_DATA_DIR, 'labeled_logs.csv')
        df.to_csv(output_path, index=False, encoding='utf-8-sig')
        print(f"\n已保存带标签数据到: {output_path}")
        
        return df

# 测试代码
if __name__ == "__main__":
    parser = ApacheLogParser()
    try:
        df = parser.parse_and_label_file('apache_access.log')
        print("\n异常请求示例:")
        attack_samples = df[df['label'] == 1].head(3)
        print(attack_samples[['url', 'status', 'label']])
    except Exception as e:
        print(f"错误: {e}")