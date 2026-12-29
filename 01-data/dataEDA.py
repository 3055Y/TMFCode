"""
EDA（Exploratory Data Analysis）编程：
    探索性数据分析编程，是一种分析数据集以总结其主要特征，通常与图形表示法结合使用
    帮我们发现，检测异常，测试假设，对数据集有一个只管的了解
"""
import pandas as pd
from collections import Counter
from config import Config
import matplotlib.pyplot as plt

# todo 1.初始化配置和数据路径
# 1.创建配置对象，获取数据文件路径
conf=Config()
# 2.从配置中获取训练集的文件路径
file_path=conf.train_datapath

# todo 2.读取数据并查看基本信息
# 1.使用panda读取文件，指定分隔符为'\t'，并指定列名
data=pd.read_csv(file_path,sep='\t',names=['text','label'])
print(f'前5行数据：\n{data.head()}')
print(f"数据的形状是：{data.shape}") #(180000,2)
print(f"总行数：{data.shape[0]},{len(data)}行")

# todo 3.统计标签分布
# 1.使用Counter统计数据中每个标签（label列）出现的次数
label_counts=Counter(data['label'])
print(f"标签分布:")
for label,count in label_counts.items():
    print(f"标签：{label},出现的次数：{count}")

# todo 4.计算标签比例
total_rows=data.shape[0]
print("标签比例:")
for label,count in label_counts.items():
    percent=count/total_rows*100
    print(f"标签：{label},比例：{percent:.2f}%")

# todo 5.分析文本长度
# 1.给数据新增一列text_length，表示当前文本的长度
data['text_length']=data['text'].str.len()
print(f"前10行的文本长度：{data.head(10)}")

# 2.打印文本长度统计
print(f"文本长度统计信息如下:")
print(f"平均长度：{data['text_length'].mean():.2f}")
print(f"长度标准差：{data['text_length'].std():.2f}")
print(f"最大长度：{data['text_length'].max():.2f}")
print(f"最小长度：{data['text_length'].min():.2f}")

# todo 6.绘制直方图
# 1.绘制文本长度直方图
data['text_length'].hist()
plt.show()

# 2.绘制标签直方图
data['label'].hist()
plt.show()

