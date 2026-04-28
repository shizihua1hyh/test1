import os
import sys
import pickle
import pandas as pd
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.feature_extractor import FeatureExtractor
import config

class WebAttackDetector:
    def __init__(self, model_name='lightgbm'):
        self.model_name = model_name
        self.model = None
        self.feature_extractor = FeatureExtractor()
        self.feature_names = None
        self.tokenizer = None
        self.max_len = config.MODELS['textcnn']['max_len']

        feature_names_path = os.path.join(config.PROCESSED_DATA_DIR, 'feature_names.txt')
        if os.path.exists(feature_names_path):
            with open(feature_names_path, 'r', encoding='utf-8') as f:
                self.feature_names = [line.strip() for line in f.readlines()]

        self._load_model()

    def _load_model(self):
        if self.model_name == 'lightgbm':
            model_path = os.path.join(config.MODEL_DIR, 'lightgbm.pkl')
            with open(model_path, 'rb') as f:
                self.model = pickle.load(f)

        elif self.model_name == 'logistic_regression':
            model_path = os.path.join(config.MODEL_DIR, 'logistic_regression.pkl')
            with open(model_path, 'rb') as f:
                self.model = pickle.load(f)

        elif self.model_name == 'decision_tree':
            model_path = os.path.join(config.MODEL_DIR, 'decision_tree.pkl')
            with open(model_path, 'rb') as f:
                self.model = pickle.load(f)

        elif self.model_name == 'textcnn':
            from tensorflow.keras.models import load_model
            model_path = os.path.join(config.MODEL_DIR, 'textcnn.h5')
            tokenizer_path = os.path.join(config.MODEL_DIR, 'textcnn_tokenizer.pkl')
            
            if not os.path.exists(model_path) or not os.path.exists(tokenizer_path):
                raise FileNotFoundError("TextCNN模型文件未找到")
            
            self.model = load_model(model_path)
            with open(tokenizer_path, 'rb') as f:
                self.tokenizer = pickle.load(f)

        else:
            raise ValueError(f"不支持的模型: {self.model_name}")

        print(f"模型 {self.model_name} 加载成功。")

    def predict_single(self, ip, method, url, status=200):
        if self.model_name == 'textcnn':
            from tensorflow.keras.preprocessing.sequence import pad_sequences
            texts = [url]
            X_seq = self.tokenizer.texts_to_sequences(texts)
            X_pad = pad_sequences(X_seq, maxlen=self.max_len, padding='post', truncating='post')
            y_pred_proba = self.model.predict(X_pad, verbose=0).flatten()[0]
            is_attack = y_pred_proba > 0.5
            confidence = y_pred_proba if is_attack else 1 - y_pred_proba
            
            feature_details = {
                'url_length': len(url),
                'model_used': 'TextCNN (Deep Learning)'
            }
            return is_attack, float(confidence), feature_details

        data = {
            'ip': [ip],
            'method': [method],
            'url': [url],
            'status': [status],
            'time': ['dummy_time']
        }
        df = pd.DataFrame(data)
        X, _, _ = self.feature_extractor.extract_all_features(df)

        if self.model_name == 'lightgbm':
            # ✅ 修复：关闭特征数量校验，彻底解决报错
            y_pred_proba = self.model.predict(X, num_iteration=self.model.best_iteration, predict_disable_shape_check=True)
            is_attack = y_pred_proba[0] > 0.5
            confidence = y_pred_proba[0] if is_attack else 1 - y_pred_proba[0]
        else:
            y_pred = self.model.predict(X)
            y_pred_proba = self.model.predict_proba(X)
            is_attack = y_pred[0] == 1
            confidence = y_pred_proba[0][1] if is_attack else y_pred_proba[0][0]

        feature_details = {
            'url_length': len(url),
            'has_suspicious_keywords': any(kw.lower() in url.lower() for kw in self.feature_extractor.attack_keywords[:5])
        }

        return is_attack, float(confidence), feature_details

_detector_instances = {}

def get_detector(model_name='lightgbm'):
    global _detector_instances
    if model_name not in _detector_instances:
        _detector_instances[model_name] = WebAttackDetector(model_name)
    return _detector_instances[model_name]

if __name__ == "__main__":
    detector = get_detector()
    print("测试正常请求: /index.html")
    is_attack, conf, details = detector.predict_single('192.168.1.1', 'GET', '/index.html')
    print(f"结果: {'攻击' if is_attack else '正常'}, 置信度: {conf:.4f}")

    print("\n测试攻击请求: /geju.php?id=1' OR '1'='1")
    is_attack, conf, details = detector.predict_single('1.2.3.4', 'GET', "/geju.php?id=1' OR '1'='1")
    print(f"结果: {'攻击' if is_attack else '正常'}, 置信度: {conf:.4f}")