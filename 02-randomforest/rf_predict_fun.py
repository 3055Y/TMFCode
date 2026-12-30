"""
基于基线模型完成最终的模型预测动作 -> 函数版，目的：结合flask，封装成API接口。

"""
import pandas as pd
import jieba
from config import Config
import pickle
conf=Config()

with open(conf.rf_model_save_path,mode='rb') as f:
    rf_model = pickle.load(f)
with open(conf.tfidf_model_save_path,mode='rb') as f:
    tfidf_model = pickle.load(f)

def rf_predict(data):
    print(f"接收到信息：{data}")
    text=data["text"]
    # jieba分词
    text_cut = " ".join(jieba.lcut(text))
    # 转换成TFIDF向量 [34980?]
    features=tfidf_model.transform([text_cut])
    # 随机森林分类器进行分类
    predict=rf_model.predict(features)[0]

    # 创建分类结果-分类名称对应字典
    classifer=pd.read_csv(conf.class_datapath,encoding='utf-8',names=['class'])['class']
    classifer_dict={}
    for index,row in enumerate(classifer):
        classifer_dict[index]=row

    # 返回结果
    result={"text":text,"pred_class":classifer_dict[predict]}
    return result

if __name__ == "__main__":
    data={"text":"从跟班到战友 灵兽伴你畅游传奇世界"}
    print(rf_predict(data))

