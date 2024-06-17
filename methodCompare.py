# 给定两种方法的结果文件（优化后和原始），绘图对比
import os
import numpy as np
import re
import matplotlib.pyplot as plt
from datetime import datetime


# FILENAME = "./RESULT/CIFAR-CNN-CLASS-3.txt"
# OPT_FILENAME = "./RESULT/WMCTS_CIFAR_CNN_1111/CIFAR-CNN-CLASS-8.txt"
# ORIGIN_FILENAME = "./RESULT/WMCTS_CIFAR_CNN_1111/CIFAR-CNN-ORIGIN.txt"
# OPT_FILENAME = "./RESULT/old/CIFAR-CNN-CLASS-9.txt"
# ORIGIN_FILENAME = "./RESULT/old/CIFAR-CNN-ORIGIN.txt"

WMCTS_OPT_FILENAME = "./RESULT/WMCTS_MNIST_CNN_0616/MNIST-CNN-CLASS-3.txt"
WMCTS_ORIGIN_FILENAME = "./RESULT/WMCTS_MNIST_CNN_0616/MNIST-CNN-ORIGIN.txt"

SOSR_OPT_FILENAME = "./RESULT/WMCTS_MNIST_CNN_0616/MNIST-CNN-CLASS-3.txt"
SOSR_ORIGIN_FILENAME = "./RESULT/WMCTS_MNIST_CNN_0616/MNIST-CNN-ORIGIN.txt"

# SAMPLE_RATE = 10
SAMPLE_RATE = 1

# YLIM_BEGIN=0
# YLIM_END=1.05
YLIM_BEGIN=0.9
YLIM_END=1.005


FIGDIR = "./FIGURE/"

def parse_confusion_matrix(matrix_str: str):
    matrix_str = re.sub(r'(?<!\]),\n(?!])', ', ', matrix_str)
    matrix_str = matrix_str.replace("tensor(", "").replace("[", "").replace("]", "").replace(")", "").strip()
    rows = matrix_str.split('\n')
    matrix = []
    for row in rows:
        matrix.append([float(cell) for cell in row.strip().split(',') if cell])
    return matrix

# 计算准确率
def accuracyOfConfusion(ConfusionMatrix):
    molecule = 0
    denominator = 0
    for i in range(len(ConfusionMatrix)):
        molecule += ConfusionMatrix[i][i]
        denominator += sum(ConfusionMatrix[i])
    return molecule/denominator

# 从特定轮数获得混淆矩阵列表
def getConfusionMatrix(content):
    ConfusionMatrixListO=[]
    # 将文件内容转为混淆矩阵列表
    # re.findall(r"ModelEval \d+\n(tensor\(.+?\))", content, re.DOTALL)
    eval_matrices = re.findall(r"\n(tensor\(.+?\))", content, re.DOTALL)
    # for matrix_str in eval_matrices:
    #     ConfusionMatrixListO.append(parse_confusion_matrix(matrix_str))
    ConfusionMatrixListO.append(parse_confusion_matrix(eval_matrices[1]))

    # # 矩阵反转
    # for mat in ConfusionMatrixListO:
    #     ConfusionMatrixList.append(reverseM(mat))
    return ConfusionMatrixListO

# 从文件获得测试混淆矩阵列表
def getConfusionMatrixListFromFile(filename):
    with open(filename, "r") as f:
        content = f.read()
        epochs = [x for x in re.split(r'Epoch \d+', content)[1:] if x != '']

    return getConfusionMatrixList(epochs)

# 从文件获得所用方法
def getMethodFromFile(filename):
    with open(filename, "r") as f:
        content = f.read()

        match = re.search(r'Method: (\S+)', content)
        if match:
            method = match.group(1)
        else:
            print("Method not found")

    return method

def getConfusionMatrixList(epochs):
    confusionMatrixList = []
    for content in epochs:
        ConfusionMatrix = getConfusionMatrix(content)[0]
        confusionMatrixList.append(ConfusionMatrix)
    return confusionMatrixList


def getAccList(confusionMatrixList):
    accList = []

    for mat in confusionMatrixList:
        accList.append(accuracyOfConfusion(mat))
    return accList

def calculate_recall(matrix):
    recalls = []
    for i in range(len(matrix)):
        tp = matrix[i][i]
        fn = sum(matrix[i]) - tp
        recall = tp / (tp + fn)
        recalls.append(recall)
    return recalls

def plot_recalls_over_epochs(confusionMatrixList, class_index, filename):
    recalls = [calculate_recall(matrix)[class_index] for matrix in confusionMatrixList]
    plt.plot(recalls)
    plt.xlabel('Epoch')
    plt.ylabel('Recall')
    plt.title(f'Class {class_index} Recall over Epochs')
    plt.savefig(filename)
    plt.close()

# 绘制所有类的recall
def drawRecalls(confusionMatrixList, dirName):
    if not os.path.exists(FIGDIR + dirName):
        os.makedirs(FIGDIR + dirName)

    for class_index in range(len(confusionMatrixList[0])):
        plot_recalls_over_epochs(confusionMatrixList, class_index, FIGDIR + dirName + f'/Recall-{class_index}')

# 比较损失函数优化后和原损失函数单一类召回率
def compareSingleRecallOfTwoLoss(origin_filename, opt_filename, dirName, class_index=None):
    if class_index is None:
        class_index = int(opt_filename.split('/')[-1].split('.')[0][-1])

    if not os.path.exists(FIGDIR + dirName):
        os.makedirs(FIGDIR + dirName)

    method = getMethodFromFile(opt_filename)

    origin_confusionMatrixList = getConfusionMatrixListFromFile(origin_filename)
    opt_confusionMatrixList = getConfusionMatrixListFromFile(opt_filename)

    origin_recalls = [calculate_recall(matrix)[class_index] for matrix in origin_confusionMatrixList]
    opt_recalls = [calculate_recall(matrix)[class_index] for matrix in opt_confusionMatrixList]
    epochs = range(1, len(origin_recalls) + 1)

    plt.plot(epochs, origin_recalls, label='origin', marker='o', linestyle='none')
    plt.plot(epochs, opt_recalls, label='optmized', marker='x', linestyle='none')
    plt.xlabel('Epoch')
    plt.ylabel('Recall')
    plt.title(f'Comparison of class {class_index} Recall over Epochs')

    # 显示图例并设置其位置
    plt.legend()  # 设置图例在右上角
    # 可选参数loc='upper right'，可以使用其他的位置如 'upper left', 'lower right', 'lower left', 'center', 等
    plt.grid(True) # 添加网格
    plt.tight_layout() # 避免图形的标题和轴标签相互重叠

    plt.savefig(FIGDIR + dirName + "/" + method + "-COMPARE-" + opt_filename.split('/')[-1].split('.')[0])
    plt.close()

# 比较优化后分类和原始算法该分类准确率变化
def compareDifferenceOfSingleRecall(origin_filename, opt_filename, dirName, class_index=None):
    if class_index is None:
        class_index = int(opt_filename.split('/')[-1].split('.')[0][-1])

    if not os.path.exists(FIGDIR + dirName):
        os.makedirs(FIGDIR + dirName)

    method = getMethodFromFile(opt_filename)

    origin_confusionMatrixList = getConfusionMatrixListFromFile(origin_filename)
    opt_confusionMatrixList = getConfusionMatrixListFromFile(opt_filename)

    origin_recalls = [calculate_recall(matrix)[class_index] for matrix in origin_confusionMatrixList]
    opt_recalls = [calculate_recall(matrix)[class_index] for matrix in opt_confusionMatrixList]
    difference_recalls = np.array(opt_recalls) - np.array(origin_recalls)
    epochs = range(1, len(origin_recalls) + 1)

    # 对每个点进行判断并绘制
    for i, val in enumerate(difference_recalls):
        color = 'b' if val > 0 else 'r'
        plt.plot(epochs[i], val, marker='o', color=color, linestyle='none', markersize=3)
    plt.xlabel('Epoch')
    plt.ylabel('Difference of Recall')
    plt.title(f'Difference of class {class_index} Recall optimized over Epochs')

    plt.grid(True) # 添加网格
    plt.tight_layout() # 避免图形的标题和轴标签相互重叠

    plt.savefig(FIGDIR + dirName + "/" + method + "-DIFFERENCE-" + opt_filename.split('/')[-1].split('.')[0])
    plt.close()


    

# 比较损失函数优化前后全局准确率
def compareAccuracyOfTwoLoss(origin_filename, opt_filename, dirName):
    if not os.path.exists(FIGDIR + dirName):
        os.makedirs(FIGDIR + dirName)

    method = getMethodFromFile(opt_filename)
    
    origin_confusionMatrixList = getConfusionMatrixListFromFile(origin_filename)
    opt_confusionMatrixList = getConfusionMatrixListFromFile(opt_filename)

    origin_acclist = getAccList(origin_confusionMatrixList)
    opt_acclist = getAccList(opt_confusionMatrixList)
    epochs = range(1, len(origin_acclist) + 1)

    plt.plot(epochs, origin_acclist, label='origin', marker='o', linestyle='none')
    plt.plot(epochs, opt_acclist, label='optmized', marker='x', linestyle='none')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title(f'Comparison of optimized or not accuracy over Epochs')

    # 显示图例并设置其位置
    plt.legend()  # 设置图例在右上角
    # 可选参数loc='upper right'，可以使用其他的位置如 'upper left', 'lower right', 'lower left', 'center', 等
    plt.grid(True) # 添加网格
    plt.tight_layout() # 避免图形的标题和轴标签相互重叠

    plt.savefig(FIGDIR + dirName + "/" + method + "-COMPARE-ALL-ACCURACY-" + opt_filename.split('/')[-1].split('.')[0])
    plt.close()

def writeConfig(resultFileName, dirname):
    config_filename = os.path.join(FIGDIR + dirname, 'config')
    # 检查文件是否存在
    file_exists = os.path.exists(config_filename)

    # 读取OPT_FILENAME的内容直到第一个Epoch
    with open(resultFileName, 'r') as file:
        content = ""
        for line in file:
            if "Epoch" in line:
                break
            content += line

    # 写入操作
    with open(config_filename, 'a' if file_exists else 'w') as file:
        file.write(resultFileName + "\n")
        file.write(content)

def compare_methods_recall_and_accuracy(wmcts_opt, wmcts_origin, sosr_opt, sosr_origin, dir_name, class_index=None):
    # 确保输出目录存在
    if not os.path.exists(FIGDIR + dir_name):
        os.makedirs(FIGDIR + dir_name)

    # 获取混淆矩阵列表
    wmcts_opt_list = getConfusionMatrixListFromFile(wmcts_opt)
    wmcts_origin_list = getConfusionMatrixListFromFile(wmcts_origin)
    sosr_opt_list = getConfusionMatrixListFromFile(sosr_opt)
    sosr_origin_list = getConfusionMatrixListFromFile(sosr_origin)

    epochs = range(1, len(wmcts_opt_list) + 1)

    # 单一分类召回率比较
    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    if class_index is None:
        class_index = int(wmcts_opt.split('/')[-1].split('.')[0][-1])

    # 取样后的epochs和数据
    sampled_epochs = epochs[::SAMPLE_RATE]
    sampled_wmcts_opt = [calculate_recall(matrix)[class_index] for matrix in wmcts_opt_list][::SAMPLE_RATE]
    sampled_wmcts_origin = [calculate_recall(matrix)[class_index] for matrix in wmcts_origin_list][::SAMPLE_RATE]
    sampled_sosr_opt = [calculate_recall(matrix)[class_index] for matrix in sosr_opt_list][::SAMPLE_RATE]
    sampled_sosr_origin = [calculate_recall(matrix)[class_index] for matrix in sosr_origin_list][::SAMPLE_RATE]

    plt.subplot(1, 2, 1)
    plt.plot(sampled_epochs, sampled_wmcts_opt, label='SCCPT')
    plt.plot(sampled_epochs, sampled_wmcts_origin, label='Origin')
    # plt.plot(sampled_epochs, sampled_sosr_opt, label='SOSR')
    # plt.plot(sampled_epochs, sampled_sosr_origin, label='SOSR Origin')
    plt.xlabel('Epoch')
    plt.ylabel('Recall')
    plt.title(f'Class {class_index} Recall Comparison')
    plt.legend()
    plt.grid(True)
    plt.ylim(YLIM_BEGIN, YLIM_END)

    # 绘制全局准确率比较
    plt.subplot(1, 2, 2)
    sampled_acc_wmcts_opt = getAccList(wmcts_opt_list)[::SAMPLE_RATE]
    sampled_acc_wmcts_origin = getAccList(wmcts_origin_list)[::SAMPLE_RATE]
    sampled_acc_sosr_opt = getAccList(sosr_opt_list)[::SAMPLE_RATE]
    sampled_acc_sosr_origin = getAccList(sosr_origin_list)[::SAMPLE_RATE]

    plt.plot(sampled_epochs, sampled_acc_wmcts_opt, label='SCCPT')
    plt.plot(sampled_epochs, sampled_acc_wmcts_origin, label='Origin')
    # plt.plot(sampled_epochs, sampled_acc_sosr_opt, label='SOSR')
    # plt.plot(sampled_epochs, sampled_acc_sosr_origin, label='SOSR Origin')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Global Accuracy Comparison')
    plt.legend()
    plt.grid(True)
    # plt.ylim(0, 1.05)

    # 保存图表
    plt.tight_layout()
    plt.savefig(FIGDIR + dir_name + "/METHOD_COMPARE_" + wmcts_opt.split('/')[-1].split('.')[0])
    plt.close()




def main():
    # 获取当前日期
    now = datetime.now()
    # 格式化日期为"月份+天"的四位数字
    formatted_date = now.strftime("%m%d")

    dataset = WMCTS_OPT_FILENAME.split('/')[-2].split('_')[1]
    model = WMCTS_OPT_FILENAME.split('/')[-2].split('_')[2]
    dirName = "METHOD_COMPARE_" + dataset + "_" + model + "_" + formatted_date

    compare_methods_recall_and_accuracy(WMCTS_OPT_FILENAME, WMCTS_ORIGIN_FILENAME, SOSR_OPT_FILENAME, SOSR_ORIGIN_FILENAME, dirName)


if __name__ == "__main__":
    main()
