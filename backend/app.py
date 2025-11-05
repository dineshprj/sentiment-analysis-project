from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import numpy as np
import re
from sentiment_model import SentimentAnalyzer
import os

app = Flask(__name__)
CORS(app)

# Initialize the sentiment analyzer
analyzer = SentimentAnalyzer()

@app.route('/')
def home():
    return jsonify({"message": "Sentiment Analysis API", "status": "running"})

@app.route('/analyze', methods=['POST'])
def analyze_sentiment():
    try:
        data = request.get_json()
        text = data.get('text', '')
        
        if not text:
            return jsonify({'error': 'No text provided'}), 400
        
        # Perform sentiment analysis
        result = analyzer.analyze(text)
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/batch_analyze', methods=['POST'])
def batch_analyze():
    try:
        data = request.get_json()
        texts = data.get('texts', [])
        
        if not texts:
            return jsonify({'error': 'No texts provided'}), 400
        
        results = []
        for text in texts:
            result = analyzer.analyze(text)
            results.append(result)
        
        return jsonify({'results': results})
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)