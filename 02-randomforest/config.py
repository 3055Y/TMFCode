# todo 1.定义配置类 -> 用于集中管理项目中所有数据文件的路径配置
class Config():
    def __init__(self):
        # --------------step1：源文件的路径------------------------
        # 1.配置训练集路径
        self.train_datapath='../01-data/train.txt'

        # 2.配置测试集路径
        self.test_datapath='../01-data/test.txt'

        # 3.配置验证集路径
        self.dev_datapath='../01-data/dev.txt'

        # 4.配置类别定义文件路径
        self.class_datapath='../01-data/class.txt'

        # 5.停用词文件路径
        self.stop_words_path='../01-data/stopwords.txt'

        # --------------step2：保存处理后的文件路径------------------------
        # 1.处理后的训练集的保存路径
        self.process_train_datapath='./data/process_train_data.csv'
        # 2.处理后的测试集的保存路径
        self.process_test_datapath='./data/process_test_data.csv'
        # 3.处理后的验证集的保存路径
        self.process_dev_datapath='./data/process_dev_data.csv'

        # --------------step3:模型保存的路径-----------------------------
        self.rf_model_save_path='./save_model/rf_model.pkl'
        self.tfidf_model_save_path='./save_model/tfidf_model.pkl'

        # -----------step4:模型预测结果的保存路径-------------------
        self.model_predict_result='./result/predict_result.txt'



# todo 2.测试配置类的功能
if __name__ == '__main__':
    config = Config()
    print(f"训练集路径: {config.train_datapath}")
    print(f"测试集路径: {config.test_datapath}")
    print(f"验证集路径：{config.dev_datapath}")
    print(f"类别定义文件路径: {config.class_datapath}")