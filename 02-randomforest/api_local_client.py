import requests

url="http://127.0.0.1:5000/predict"
try:
    text=input("请输入新闻标题：")
    r=requests.post(url,json={"text":text})
    print(f"结果：{r.json()}")

except Exception as e:
    print(f"出现异常：{e}")