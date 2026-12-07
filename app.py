from flask import Flask,render_template,request,jsonify
from ml_core import DATASETS,MODEL_NAMES,evaluate
app=Flask(__name__)
@app.route('/')
def index():return render_template('index.html',datasets=DATASETS.keys(),models=MODEL_NAMES)
@app.route('/api/evaluate',methods=['POST'])
def api_evaluate():
    data=request.get_json(silent=True) or {}
    try:
        result=evaluate(str(data.get('dataset','iris')),str(data.get('model','knn')),float(data.get('test_size',.25)))
        return jsonify(result)
    except (ValueError,TypeError) as e:
        return jsonify({'error':str(e)}),400
if __name__=='__main__':app.run(debug=False,port=5002)
