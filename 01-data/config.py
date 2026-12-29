# todo 1.定义配置类 -> 用于集中管理项目中所有数据文件的路径配置
class Config():
    def __init__(self):
        # 1.配置训练集路径
        self.train_datapath='./train.txt'

        # 2.配置测试集路径
        self.test_datapath='./test.txt'

        # 3.配置验证集路径
        self.dev_datapath='./dev.txt'

        # 4.配置类别定义文件路径
        self.class_datapath='./class.txt'

        # 5.停用词文件路径
        self.stop_words_path='./stop_words.txt'


# todo 2.测试配置类的功能
if __name__ == '__main__':
    config = Config()
    print(f"训练集路径: {config.train_datapath}")
    print(f"测试集路径: {config.test_datapath}")
    print(f"验证集路径：{config.dev_datapath}")
    print(f"类别定义文件路径: {config.class_datapath}")