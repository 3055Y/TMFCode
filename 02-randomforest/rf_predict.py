# 基于基线模型完成最终的模型预测动作
import pandas as pd
import pickle # 用于模型和向量化器的 序列化存储
from config import Config
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score

# 忽略警告
import warnings
warnings.filterwarnings('ignore')
conf=Config()

# todo 2.加载模型和向量化器
# 1.加载模型
with open(conf.rf_model_save_path,'rb') as f:
    rf=pickle.load(f)
# 2.加载向量化器
with open(conf.tfidf_model_save_path,'rb') as f:
    tfidf=pickle.load(f)

# todo 3.读取dev验证集数据
df_data=pd.read_csv(conf.process_dev_datapath)
words=df_data["words"]

# todo 4.对上述的验证集数据进行向量化
features=tfidf.transform(words)

# todo 5. 具体的预测动作
y_pred=rf.predict(features)
y_true=df_data["label"]
print(f"准确率:{accuracy_score(y_true,y_pred):.4f}")
print(f"精确率(mirco):{precision_score(y_true,y_pred,average='micro'):.4f}")
print(f"召回率(mirco):{recall_score(y_true,y_pred,average='micro'):.4f}")
print(f"F1-score:{f1_score(y_true,y_pred,average='micro'):.4f}")

# todo 6.保存结果
df_data["predict"]=y_pred
df_data.to_csv(conf.model_predict_result,sep='\t',index=False)
print(f"基线模型预测结果已经保存！")