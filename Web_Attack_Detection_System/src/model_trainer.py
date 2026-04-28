import os
import sys
import pickle
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, roc_auc_score, roc_curve)
import lightgbm as lgb

import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Conv1D, GlobalMaxPooling1D, Dense, Dropout

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

class ModelTrainer:
    def __init__(self):
        self.models = {}
        self.results = {}
        self.feature_names = None
        
        self.tokenizer = None
        self.max_len = config.MODELS['textcnn']['max_len']

        feature_names_path = os.path.join(config.PROCESSED_DATA_DIR, 'feature_names.txt')
        if os.path.exists(feature_names_path):
            with open(feature_names_path, 'r', encoding='utf-8') as f:
                self.feature_names = [line.strip() for line in f.readlines()]

    def load_data(self):
        print("正在加载数据...")
        train_df = pd.read_csv(os.path.join(config.PROCESSED_DATA_DIR, 'train.csv'))
        val_df = pd.read_csv(os.path.join(config.PROCESSED_DATA_DIR, 'val.csv'))
        test_df = pd.read_csv(os.path.join(config.PROCESSED_DATA_DIR, 'test.csv'))
        
        X_train = train_df.drop('label', axis=1).values
        y_train = train_df['label'].values
        X_val = val_df.drop('label', axis=1).values
        y_val = val_df['label'].values
        X_test = test_df.drop('label', axis=1).values
        y_test = test_df['label'].values
        
        print(f"数据加载完成: 训练集{len(X_train)}, 验证集{len(X_val)}, 测试集{len(X_test)}")
        return X_train, X_val, X_test, y_train, y_val, y_test

    def _prepare_text_data(self):
        from tensorflow.keras.preprocessing.text import Tokenizer
        from tensorflow.keras.preprocessing.sequence import pad_sequences
        
        labeled_path = os.path.join(config.PROCESSED_DATA_DIR, 'labeled_logs.csv')
        df_full = pd.read_csv(labeled_path)
        
        texts = df_full['url'].fillna('').astype(str).tolist()
        labels = df_full['label'].values
        
        self.tokenizer = Tokenizer(num_words=10000, oov_token='<OOV>')
        self.tokenizer.fit_on_texts(texts)
        
        X_seq = self.tokenizer.texts_to_sequences(texts)
        X_pad = pad_sequences(X_seq, maxlen=self.max_len, padding='post', truncating='post')
        
        tokenizer_path = os.path.join(config.MODEL_DIR, 'textcnn_tokenizer.pkl')
        with open(tokenizer_path, 'wb') as f:
            pickle.dump(self.tokenizer, f)
        print(f"Tokenizer已保存至: {tokenizer_path}")
        
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(X_pad, labels, test_size=0.2, random_state=42)
        X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42)
        
        return X_train, X_val, X_test, y_train, y_val, y_test

    def _prepare_text_for_prediction(self, df):
        from tensorflow.keras.preprocessing.sequence import pad_sequences
        
        if self.tokenizer is None:
            tokenizer_path = os.path.join(config.MODEL_DIR, 'textcnn_tokenizer.pkl')
            with open(tokenizer_path, 'rb') as f:
                self.tokenizer = pickle.load(f)
        
        texts = df['url'].fillna('').astype(str).tolist()
        X_seq = self.tokenizer.texts_to_sequences(texts)
        X_pad = pad_sequences(X_seq, maxlen=self.max_len, padding='post', truncating='post')
        return X_pad

    def train_logistic_regression(self, X_train, y_train):
        print("\n正在训练逻辑回归模型...")
        model = LogisticRegression(random_state=config.PREPROCESSING['random_state'], max_iter=1000)
        model.fit(X_train, y_train)
        self.models['logistic_regression'] = model
        print("逻辑回归训练完成。")
        return model

    def train_decision_tree(self, X_train, y_train):
        print("\n正在训练决策树模型...")
        model = DecisionTreeClassifier(random_state=config.PREPROCESSING['random_state'])
        model.fit(X_train, y_train)
        self.models['decision_tree'] = model
        print("决策树训练完成。")
        return model

    def train_lightgbm(self, X_train, y_train, X_val, y_val):
        print("\n正在训练LightGBM模型...")
        params = config.MODELS['lightgbm']
        
        train_data = lgb.Dataset(X_train, label=y_train)
        val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)

        model = lgb.train(
            params,
            train_data,
            valid_sets=[val_data],
            callbacks=[lgb.early_stopping(stopping_rounds=10, verbose=False)]
        )
        self.models['lightgbm'] = model
        print("LightGBM训练完成。")
        return model

    def train_textcnn(self, df_train, df_val, df_test, y_train, y_val, y_test):
        print("\n正在训练TextCNN深度学习模型...")
        
        X_train, X_val, X_test, y_train_text, y_val_text, y_test_text = self._prepare_text_data()
        
        vocab_size = len(self.tokenizer.word_index) + 1
        embedding_dim = config.MODELS['textcnn']['embedding_dim']
        
        model = Sequential([
            Embedding(vocab_size, embedding_dim, input_length=self.max_len),
            Conv1D(128, 5, activation='relu'),
            GlobalMaxPooling1D(),
            Dense(64, activation='relu'),
            Dropout(0.5),
            Dense(1, activation='sigmoid')
        ])
        
        model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
        
        epochs = config.MODELS['textcnn']['epochs']
        batch_size = config.MODELS['textcnn']['batch_size']
        
        history = model.fit(
            X_train, y_train_text,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=(X_val, y_val_text),
            verbose=1
        )
        
        self.models['textcnn'] = model
        self.models['textcnn_history'] = history
        self._textcnn_test_data = (X_test, y_test_text)
        print("TextCNN训练完成。")
        return model

    def evaluate_model(self, model_name, X_test, y_test):
        print(f"\n正在评估 {model_name} ...")
        model = self.models[model_name]
        
        if model_name == 'lightgbm':
            y_pred_proba = model.predict(X_test, num_iteration=model.best_iteration)
            y_pred = (y_pred_proba > 0.5).astype(int)
        else:
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        
        self.results[model_name] = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'roc_auc': roc_auc,
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba
        }
        
        print(f"Accuracy:  {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1:        {f1:.4f}")
        print(f"ROC-AUC:   {roc_auc:.4f}")
        
        return self.results[model_name]

    def plot_results(self, X_test, y_test):
        print("\n正在生成结果图表...")
        
        plt.figure(figsize=(10, 6))
        for model_name in self.results:
            # 跳过TextCNN，因为它的测试集不一样
            if model_name == 'textcnn':
                continue
            fpr, tpr, _ = roc_curve(y_test, self.results[model_name]['y_pred_proba'])
            plt.plot(fpr, tpr, label=f'{model_name} (AUC = {self.results[model_name]["roc_auc"]:.4f})')
        
        plt.plot([0, 1], [0, 1], 'k--')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve Comparison')
        plt.legend()
        plt.grid(True)
        roc_path = os.path.join(config.IMAGE_DIR, 'roc_curve.png')
        plt.savefig(roc_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"ROC曲线已保存至: {roc_path}")
        
        if 'lightgbm' in self.models:
            plt.figure(figsize=(12, 8))
            lgb.plot_importance(self.models['lightgbm'], max_num_features=15, importance_type='gain')
            plt.title('LightGBM Feature Importance (Gain)')
            plt.tight_layout()
            fi_path = os.path.join(config.IMAGE_DIR, 'feature_importance.png')
            plt.savefig(fi_path, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"特征重要性图已保存至: {fi_path}")
        
        metrics = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
        model_names = [m for m in self.results.keys() if m != 'textcnn']
        
        plt.figure(figsize=(12, 6))
        x = np.arange(len(metrics))
        width = 0.25
        
        for i, model_name in enumerate(model_names):
            values = [self.results[model_name][m] for m in metrics]
            plt.bar(x + i*width, values, width, label=model_name)
        
        plt.xlabel('Metrics')
        plt.ylabel('Score')
        plt.title('Model Performance Comparison')
        plt.xticks(x + width/2, metrics)
        plt.legend()
        plt.ylim([0, 1.05])
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        comp_path = os.path.join(config.IMAGE_DIR, 'model_comparison.png')
        plt.savefig(comp_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"模型对比图已保存至: {comp_path}")
    
    
    def save_models(self):
        print("\n正在保存模型...")
        for model_name, model in self.models.items():
            if model_name == 'textcnn':
                model_path = os.path.join(config.MODEL_DIR, f'{model_name}.h5')
                model.save(model_path)
            elif model_name == 'textcnn_history':
                continue
            else:
                model_path = os.path.join(config.MODEL_DIR, f'{model_name}.pkl')
                with open(model_path, 'wb') as f:
                    pickle.dump(model, f)
            print(f"  {model_name} 已保存至: {model_path}")
        
        results_path = os.path.join(config.MODEL_DIR, 'evaluation_results.pkl')
        with open(results_path, 'wb') as f:
            pickle.dump(self.results, f)
        print(f"评估结果已保存至: {results_path}")

    def run_full_training(self):
        print("="*50)
        print("开始模型训练与评估")
        print("="*50)
        
        train_df = pd.read_csv(os.path.join(config.PROCESSED_DATA_DIR, 'train.csv'))
        val_df = pd.read_csv(os.path.join(config.PROCESSED_DATA_DIR, 'val.csv'))
        test_df = pd.read_csv(os.path.join(config.PROCESSED_DATA_DIR, 'test.csv'))
        
        X_train = train_df.drop('label', axis=1).values
        y_train = train_df['label'].values
        X_val = val_df.drop('label', axis=1).values
        y_val = val_df['label'].values
        X_test = test_df.drop('label', axis=1).values
        y_test = test_df['label'].values
        
        print(f"数据加载完成: 训练集{len(X_train)}, 验证集{len(X_val)}, 测试集{len(X_test)}")
        
        self.train_logistic_regression(X_train, y_train)
        self.train_decision_tree(X_train, y_train)
        self.train_lightgbm(X_train, y_train, X_val, y_val)
        self.train_textcnn(train_df, val_df, test_df, y_train, y_val, y_test)
        
        print("\n" + "="*50)
        print("模型评估结果")
        print("="*50)
        
        for model_name in ['logistic_regression', 'decision_tree', 'lightgbm']:
            self.evaluate_model(model_name, X_test, y_test)
        
        print("\n正在评估 textcnn ...")
        X_test_pad, y_test_text = self._textcnn_test_data
        model = self.models['textcnn']
        y_pred_proba = model.predict(X_test_pad, verbose=0).flatten()
        y_pred = (y_pred_proba > 0.5).astype(int)
        
        accuracy = accuracy_score(y_test_text, y_pred)
        precision = precision_score(y_test_text, y_pred, zero_division=0)
        recall = recall_score(y_test_text, y_pred, zero_division=0)
        f1 = f1_score(y_test_text, y_pred, zero_division=0)
        roc_auc = roc_auc_score(y_test_text, y_pred_proba)
        
        self.results['textcnn'] = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'roc_auc': roc_auc,
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba
        }
        
        print(f"Accuracy:  {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1:        {f1:.4f}")
        print(f"ROC-AUC:   {roc_auc:.4f}")
        
        self.plot_results(X_test, y_test)
        self.save_models()
        
        print("\n" + "="*50)
        print("✅ 所有模型训练、评估与保存完成！")
        print("="*50)

if __name__ == "__main__":
    trainer = ModelTrainer()
    trainer.run_full_training()