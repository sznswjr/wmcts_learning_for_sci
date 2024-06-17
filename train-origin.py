# coding=utf-8
# todo: 是否使用预训练模型添加选项
import time
from datetime import datetime
import configparser
import ast
import argparse
from enum import Enum

import torch
import torch.nn as nn
from sklearn.metrics import roc_curve, auc

from torch.autograd import Variable
from torchvision import datasets, transforms
from models import CNNModel, AlexNet, VGG16, CNNModel_CIFAR

import loss_user_define
import os

# 创建解析器
parser = argparse.ArgumentParser(description="启动训练脚本并读取配置文件")
parser.add_argument('--config', default='config.ini', help='配置文件的路径')

# 解析参数
args = parser.parse_args()

# 读取配置文件
config = configparser.ConfigParser()
config.read(args.config)

# 输出结果目录名
RESULTDIR = "./RESULT/"
# 加载规避点目录名
MODELDIR = "./MODEL/"

# MNIST数据集
class MNISTDataset(torch.utils.data.Dataset):
    def __init__(self, train, transform, download):
        # 加载原始数据集
        self.dataset = datasets.MNIST('DATASET',train=train,transform=transforms.ToTensor(),download=download)
        return
    
    # 继承Dataset类需要实现的方法，表示数据集大小
    def __len__(self):
        return len(self.dataset)
    # 继承Dataset类需要实现的方法，用于从数据集中取数据
    def __getitem__(self, index):
        return self.dataset[index]
    
realtransform = transforms.Compose(
    [transforms.ToTensor(),
     transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])

# CIFAR数据集
class CIFAR10Dataset(torch.utils.data.Dataset):
    def __init__(self, train, transform, download):
        # 加载原始数据集
        self.dataset = datasets.CIFAR10('DATASET', train=train, transform=transform, download=download)
        return

    # 继承Dataset类需要实现的方法，表示数据集大小
    def __len__(self):
        return len(self.dataset)

    # 继承Dataset类需要实现的方法，用于从数据集中取数据
    def __getitem__(self, index):
        return self.dataset[index]
    
# 根据配置文件初始化神经网络
def getModelFromConfig():
    print("Using model " + config.get('MODEL', 'model'))
    model = None
    if config.get('Dataset', 'dataset')=="MNIST" and config.get('MODEL', 'model')=="CNN":
        model = CNNModel()
        model_path = MODELDIR + "pretrainedModel/MNIST-CNN-ORIGIN-epoch10.pt"
    elif config.get('Dataset', 'dataset')=="CIFAR" and config.get('MODEL', 'model')=="CNN":
        model = CNNModel_CIFAR()
        model_path = MODELDIR + "pretrainedModel/CIFAR-CNN-ORIGIN-epoch50.pt"
    elif config.get('MODEL', 'model')=="VGG16":
        model = VGG16()
        model_path = MODELDIR + "pretrainedModel/VGG16-ORIGIN.pt"
    else:
        raise ValueError("No proper model!")
    
    # 加载模型参数
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path))
        print(f"Loaded model parameters from {model_path}")
    else:
        print(f"Model parameter file {model_path} does not exist, proceeding without loading parameters.")
    
    return model


# 根据配置文件获得权重列表
def getWeightFromConfig():
    weight_str = config.get('Weight', 'weight')
    weight = ast.literal_eval(weight_str)
    return weight

# 保存模型参数
def savedict(model, filename):
    torch.save(model.state_dict(), MODELDIR + filename + "-epoch50.pt")
    
# 读取模型参数
def loaddict(filename):
    return torch.load(MODELDIR + filename + ".pt")

# 绘制混淆矩阵
def confusion_matrix(preds, labels, conf_matrix):
    preds = torch.argmax(preds, 1)
    for (p, t) in zip(preds, labels):
        conf_matrix[p, t] += 1
    return conf_matrix


# 按普通逻辑训练，将训练数据保存到指定文件中
def normaltrain(train_loader, test_loader, num_epoch, resultDir, filename, save, learning_rate=0.0002):
    # 训练模型
    model = getModelFromConfig()
    # 将模型放置在GPU上
    model.cuda()

    # 根据config定义损失函数
    weight = torch.tensor(getWeightFromConfig()).cuda()
    if config.get('METHOD', 'method')=='SOSR':
        criterion = loss_user_define.SOSRLoss(weight=weight)
    elif config.getboolean('LOSS', 'ifopt'):
        epsilon = float(config.get('LOSS', 'epsilon'))
        delta = float(config.get('LOSS', 'delta'))
        criterion = loss_user_define.CrossEntropyLoss(weight=weight, epsilon=epsilon, delta=delta)
    else:
        criterion = nn.CrossEntropyLoss()

    # 定义优化器
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, betas=(0.5, 0.999))
    # 打开数据保存文件
    with open(resultDir + '/' + filename + '.txt', 'w', encoding='utf-8') as file:
         # Write training configurations to the file
        config_strings = [
            f"Method: {config.get('METHOD', 'method')}",
            f"Model: {config.get('MODEL', 'model')}",
            f"Dataset: {config.get('Dataset', 'dataset')}",
            f"Learning Rate: {learning_rate}",
            f"Epsilon: {config.get('LOSS', 'epsilon') if config.getboolean('LOSS', 'ifopt') else 'N/A'}",
            f"Delta: {config.get('LOSS', 'delta') if config.getboolean('LOSS', 'ifopt') else 'N/A'}",
            f"Weight: {getWeightFromConfig()}"
        ]
        file.write("\n".join(config_strings) + "\n\n")

        # 开始训练
        for epoch in range(num_epoch):
            file.write('Epoch ' + str(epoch) + '\n')

            # 当前一轮模型在训练集上的混淆矩阵
            train_confusion = torch.zeros(10, 10)

            # 训练时需要设置为训练模式
            model = model.train()

            # 从数据集加载器中读取一个batch的数据
            for img, label in train_loader:
                # 图片数据
                img = Variable(img.cuda())
                # 标签数据
                label = Variable(label.cuda())

                # 自动调用前向传播
                output = model(img)
                loss = criterion(output, label)

                # 反向传播，每个batch需要先将优化器累计梯度清零
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                # 计算每个batch上的分类的准确率
                if config.get('METHOD', 'method')=='SOSR':
                    prediction = torch.argmin(output, 1)
                else:
                    prediction = torch.argmax(output, 1)
                # res = prediction == label
                for (l, p) in zip(label, prediction):
                    train_confusion[l, p] += 1

            train_total_correct = torch.diag(train_confusion).sum().item()
            train_total_samples = train_confusion.sum().item()
            train_accuracy = 100 * train_total_correct / train_total_samples
            print(f"Epoch {epoch}, Training Loss: {loss.item()}, Training Accuracy: {train_accuracy}%")
            file.write(str(train_confusion) + '\n')

            # 测试
            eval_confusion = torch.zeros(10, 10)
            # 测试时需要设置为测试模式
            model = model.eval()
            # 测试集不训练
            for img, label in test_loader:
                # 图片数据
                img = Variable(img.cuda())
                # 标签数据
                label = Variable(label.cuda())

                # 自动调用前向传播
                output = model(img)
                loss = criterion(output, label)

                # 记录误差
                # eval_loss += loss.item()

                # 计算每个batch上的分类的准确率
                if config.get('METHOD', 'method')=='SOSR':
                    prediction = torch.argmin(output, 1)
                else:
                    prediction = torch.argmax(output, 1)
                for (l, p) in zip(label, prediction):
                    eval_confusion[l, p] += 1
                # res = prediction == label

            eval_total_correct = torch.diag(eval_confusion).sum().item()
            eval_total_samples = eval_confusion.sum().item()
            eval_accuracy = 100 * eval_total_correct / eval_total_samples
            eval_class_accuracies = 100 * torch.diag(eval_confusion) / eval_confusion.sum(1)
            print(f"Epoch {epoch}, Testing Loss: {loss.item()}, Testing Accuracy: {eval_accuracy}%")
            for i, acc in enumerate(eval_class_accuracies):
                print(f"Class {i} Testing Accuracy: {acc.item()}%")
            file.write(str(eval_confusion) + '\n')

        if save:
            savedict(model, filename)

def getResultDir():
    method = config.get('METHOD', 'method')
    dataset = config.get('Dataset', 'dataset')
    model = config.get('MODEL', 'model')
    # 获取当前日期
    now = datetime.now()
    # 格式化日期为"月份+天"的四位数字
    formatted_date = now.strftime("%m%d")
    if not os.path.exists(RESULTDIR + method + "_" + dataset + "_" + model + "_" + formatted_date):
        os.makedirs(RESULTDIR + method + "_" + dataset + "_" + model + "_" + formatted_date)
    return RESULTDIR + method + "_" + dataset + "_" + model + "_" + formatted_date



def main():
    # parser = argparse.ArgumentParser(description="Dataset and Download control.")
    # parser.add_argument("--dataset", type=str, choices=["MNIST", "CIFAR"], default="MNIST", help="Dataset to use (MNIST/CIFAR).")
    # parser.add_argument("--download", action="store_true", help="If set, the dataset will be downloaded.")

    # args = parser.parse_args()


    dataset_type = config.get('Dataset', 'dataset')
    download = config.getboolean('Dataset', 'download')
    epoch = config.getint('Training', 'num_epochs')
    filename = config.get('Result', 'filename')
    lr = config.getfloat('Training', 'learning_rate')

    resultDir = getResultDir()


    if dataset_type == "MNIST":
        # 训练集加载器
        train_loader = torch.utils.data.DataLoader(
            MNISTDataset(train=True, transform=transforms.ToTensor(), download=download),
            batch_size=64, shuffle=True)
        # 测试集加载器
        test_loader = torch.utils.data.DataLoader(
            MNISTDataset(train=False, transform=transforms.ToTensor(), download=download),
            batch_size=128, shuffle=False)
    elif dataset_type == "CIFAR":
        # 训练集加载器
        train_loader = torch.utils.data.DataLoader(
            CIFAR10Dataset(train=True, transform=realtransform, download=download),
            batch_size=64, shuffle=True)
        # 测试集加载器
        test_loader = torch.utils.data.DataLoader(
            CIFAR10Dataset(train=False, transform=realtransform, download=download),
            batch_size=128, shuffle=False)
    else:
        print("Unsurported dataset!")
        return
    
     # 记录并打印训练开始的时间戳
    start_time = time.time()
    print(f"Training started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # 使用普通逻辑进行训练，并将训练数据保存到指定文件中
    normaltrain(train_loader, test_loader, epoch, resultDir, filename, True, lr)

    # 记录并打印训练结束的时间戳
    end_time = time.time()
    elapsed_time = end_time - start_time
    print(f"Training ended at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Training completed in {elapsed_time:.2f} seconds.")
    
if __name__ == '__main__':
    main()
