import pandas as pd
import jieba
from config import Config

# todo 1.初始化配置文件
# 1.创建配置文件对象
conf=Config()

# 2.定义变量，记录待处理的文件路径
current_path=conf.dev_datapath

# 3.读取数据
df=pd.read_csv(current_path,sep='\t',names=['text','label'])
print(f"数据集的前五行数据：\n{df.head()}")

# 4.进行分词处理，对输入文本进行分词，并限制前30个词
def cut_sentence(s):
    return ' '.join(jieba.lcut(s[:30]))

# 5.对每行文本进行分词并存储到words列
df['words']=df.text.apply(cut_sentence)
print(f"分词处理后的数据集的前5行数据:\n{df.head()}")

# 6.保存处理后的数据
if 'train' in current_path:
    df.to_csv(conf.process_train_datapath,index=False)
    print(f"训练集保存成功，存储路径为：{conf.process_train_datapath}")
elif 'test' in current_path:
    df.to_csv(conf.process_test_datapath,index=False)
    print(f"测试集保存成功，存储路径为{conf.process_test_datapath}")
elif 'dev' in current_path:
    df.to_csv(conf.process_dev_datapath,index=False)
    print(f"验证集保存成功，存储路径为{conf.process_dev_datapath}")