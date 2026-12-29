"""
该脚本：用于实现集成学习-> 随机森林模型的训练和保存模型的动作。
"""
import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score
from sklearn.model_selection import train_test_split

from config import Config
from tqdm import tqdm     # 引入tqdm用于进度条

# todo 1.Pandas的基础设置
conf=Config()

# todo 2.读取训练集数据
# 1.Pandas读取训练数据，仅取前2w条数据（目的:控制数据量，加快训练速度）
df=pd.read_csv(conf.process_train_datapath)[:20000]
# 2.提取标签列
label=df["label"]
# 3，提取特征列
words=df["words"]

# todo 3. 文本特征提取
# 1.提取停用词（对分类无意义的词）
stop_words=open(conf.stop_words_path,encoding="utf-8").read().split()

# 2.初始化TF-IDF向量化器，指定停用词表
tfidf=TfidfVectorizer(stop_words=stop_words)

# 3.对文本特征进行拟合（学习词汇表）
"""
fit（学习）：扫描全部文本 words，过滤掉停用词，建立全局词汇表，并统计每个词在多少篇文档里出现过（算出 IDF 权重）。
transform（转换）：计算每条文本中每个词的 TF-IDF 值，最终返回一个稀疏矩阵 features
"""
features=tfidf.fit_transform(words)

# 4.查看生成的词汇表
print(f"生成的词汇表：{tfidf.get_feature_names_out()}")

# 5.查看词汇表中 词 和 索引的映射关系(字典，词 -> 列索引)
# print(f"tdidf_vocabulary:{tfidf.vocabulary_}")

# todo 4.模型的训练和评估
# 1.划分训练集和测试集
x_train,x_test,y_train,y_test=train_test_split(features,label,test_size=0.2,random_state=42)

# 2.创建随机森林分类器模型
model=RandomForestClassifier()

# 3.训练模型，并使用tqdm显示进度条
for _ in tqdm(range(1)):
    model.fit(x_train,y_train)

# 4. 模型的预测和评估
y_pred=model.predict(x_test)
print(f"预测结果：{y_pred[:10]}")
print(f"准确率：{accuracy_score(y_test,y_pred):.4f}")

# 5.扩展:
print(f"精确率(mirco):{precision_score(y_test,y_pred,average='micro'):.4f}")
print(f"召回率(mirco):{recall_score(y_test,y_pred,average='micro'):.4f}")
print(f"F1-score:{f1_score(y_test,y_pred,average='micro'):.4f}")

# todo 5. 保存模型和向量化器
# 1.保存训练好的随机森林模型
with open(conf.rf_model_save_path,'wb') as f:
    pickle.dump(model,f)

# 2.保存训练好的TF-IDF 向量化器，后续预测时，需要使用同一个向量化器
with open(conf.tfidf_model_save_path,'wb') as f:
    pickle.dump(tfidf,f)

# 3.提示保存成功
print(f"模型保存成功，模型保存路径为{conf.rf_model_save_path}")
print(f"向量化器保存成功，保存路径为{conf.tfidf_model_save_path}")