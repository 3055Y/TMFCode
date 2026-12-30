# 封装给用户使用的前端页面

import streamlit as st
import requests
import time

# todo 1.通过streamlit创建画面
# 1. 设置标题
st.title('投满分分类项目')
st.write("这是一个投满分分类项目")

# 2. 获取用户输入的文本
text=st.text_input("请输入文本：")

# todo 2. 后台发送请求
url=("http://127.0.0.1:5000/predict")
if st.button('基于随机森林模型获取分类'):
    start_time=time.time()
    try:
        r = requests.post(url, json={"text": text})
        print(f"结果：{r.json()}")
        total_time=(time.time()-start_time)*1000
        st.write(f"耗时：{total_time:.2f} ms")
        # 显示预测结果到网页
        st.write(f"预测结果：{r.json()['pred_class']}")
    except:
        print(f"出现异常")