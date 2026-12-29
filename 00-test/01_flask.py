from flask import Flask,send_file,render_template
# Flask：可以创建Web应用
# send_file；用于发送文件响应
# render_template：用于渲染模板并返回响应

# todo 1.创建app对象
app=Flask(__name__)

# todo 2.创建预测接口(路由 + 视图函数)
@app.route('/',methods=['GET'])
def predict1():
    return render_template("index.html")

@app.route('/ljw',methods=['GET'])
def predict2():
    return send_file('imgs/ljw.jpg')

if __name__ == '__main__':
    app.run(host='127.0.0.1',port=5000,debug=True)