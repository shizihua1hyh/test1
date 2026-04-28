from flask import Flask, render_template, request, jsonify
import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.detector import get_detector
import config

app = Flask(__name__)

print("正在加载检测模型...")
detector = get_detector('lightgbm')
print("模型加载完成！")

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/detect')
def detect_page():
    return render_template('detect.html')

@app.route('/performance')
def performance_page():
    return render_template('performance.html')

@app.route('/api/predict', methods=['POST'])
def api_predict():
    try:
        data = request.get_json()
        
        ip = data.get('ip', '127.0.0.1')
        method = data.get('method', 'GET')
        url = data.get('url', '/')
        status = data.get('status', 200)
        model_name = data.get('model', 'lightgbm')
        
        detector = get_detector(model_name)
        
        is_attack, confidence, details = detector.predict_single(ip, method, url, status)
        
        return jsonify({
            'success': True,
            'result': {
                'is_attack': bool(is_attack),
                'confidence': float(confidence),
                'label': '异常访问' if is_attack else '正常访问',
                'model_used': model_name,
                'details': details
            }
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

if __name__ == '__main__':
    print("="*50)
    print("WEB异常访问行为检测系统 - Web服务启动")
    print("="*50)
    print(f"请在浏览器中访问: http://{config.FLASK['host']}:{config.FLASK['port']}")
    print("="*50)
    
    app.run(
        host=config.FLASK['host'],
        port=config.FLASK['port'],
        debug=config.FLASK['debug']
    )