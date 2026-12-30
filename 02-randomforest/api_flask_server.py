"""
该较笨用于实现：flask的服务端，理解为：服务器即可，该脚本必须先启动，其他的flask服务才能成功访问。
"""

from flask import Flask,request,jsonify
from rf_predict_fun import rf_predict


# todo 1.创建app应用
app=Flask(__name__)

# todo 2.创建预测接口（路由+视图函数）
@app.route("/predict",methods=["POST"])
def predict():
    data=request.get_json()
    print(f"data:{data}")
    result=rf_predict(data)
    return jsonify(result)


# todo 3.启动app应用
if __name__=="__main__":
    app.run(host='127.0.0.1',port=5000,debug=True)