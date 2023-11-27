import os
import numpy as np
import re
import matplotlib.pyplot as plt
from datetime import datetime


RESULT_DIR = "TMP/SOLID_RESULT/WMCTS_MNIST_CNN_1120"

FILENAME = "./RESULT/CIFAR-CNN-CLASS-3.txt"
OPT_FILENAME = "./RESULT/SOSR_CIFAR_CNN_1114/CIFAR-CNN-CLASS-5.txt"
ORIGIN_FILENAME = "./RESULT/SOSR_CIFAR_CNN_1114/CIFAR-CNN-ORIGIN.txt"
# OPT_FILENAME = "./RESULT/old/CIFAR-CNN-CLASS-9.txt"
# ORIGIN_FILENAME = "./RESULT/old/CIFAR-CNN-ORIGIN.txt"


FIGDIR = "./FIGURE/"

def parse_confusion_matrix(matrix_str: str):
    matrix_str = re.sub(r'(?<!\]),\n(?!])', ', ', matrix_str)
    matrix_str = matrix_str.replace("tensor(", "").replace("[", "").replace("]", "").replace(")", "").strip()
    rows = matrix_str.split('\n')
    matrix = []
    for row in rows:
        matrix.append([float(cell) for cell in row.strip().split(',') if cell])
    return matrix


def reverseM(mat):
    return [[mat[j][i] for j in range(len(mat))] for i in range(len(mat))]


def averageOfList(data):
    return sum(data) / len(data)

# 计算准确率
def accuracyOfConfusion(ConfusionMatrix):
    molecule = 0
    denominator = 0
    for i in range(len(ConfusionMatrix)):
        molecule += ConfusionMatrix[i][i]
        denominator += sum(ConfusionMatrix[i])
    return molecule/denominator

# 计算单分类准确率
def singleAccuracyOfConfusion(ConfusionMatrix):
    anslist = []
    for i in range(len(ConfusionMatrix)):
        anslist.append(ConfusionMatrix[i][i]/sum(ConfusionMatrix[i]))
    return anslist

# 计算单分类F1值
def singleF1OfConfusion(ConfusionMatrix):
    anslist = []
    for i in range(len(ConfusionMatrix)):
        total = 0
        for j in range(len(ConfusionMatrix)):
            total += ConfusionMatrix[j][i]
        precision = ConfusionMatrix[i][i]/total
        recall = ConfusionMatrix[i][i]/sum(ConfusionMatrix[i])
        F1 = 2*precision*recall/(precision+recall)
        anslist.append(F1)
    return anslist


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


# 获得最佳准确率矩阵索引
def getBestModelIndex(ConfusionMatrixList):
    acclist=[]
    bestModelIndex=0
    for mat in ConfusionMatrixList:
        acclist.append(accuracyOfConfusion(mat))
    bestModelIndex=acclist.index(max(acclist))
    return bestModelIndex

# 打印某一轮数内信息
def printInfo(ConfusionMatrixList):
    bestModelIndex=getBestModelIndex(ConfusionMatrixList)

    bestModel=ConfusionMatrixList[bestModelIndex]
    print("accuracy:", accuracyOfConfusion(bestModel))
    print("singleAccuracy:", singleAccuracyOfConfusion(bestModel))
    print("singleF1:", singleF1OfConfusion(bestModel))
    print("F1:", averageOfList(singleF1OfConfusion(bestModel)))


def getConfusionMatrixList(epochs):
    confusionMatrixList = []
    for content in epochs:
        ConfusionMatrix = getConfusionMatrix(content)[0]
        confusionMatrixList.append(ConfusionMatrix)
    return confusionMatrixList


def getBestAccList(epochs):
    bestacclist = []

    for content in epochs:
        ConfusionMatrixList = getConfusionMatrix(content)

        bestModelIndex = getBestModelIndex(ConfusionMatrixList)
        bestModel = ConfusionMatrixList[bestModelIndex]
        bestacclist.append(accuracyOfConfusion(bestModel))

    return bestacclist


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



def printInfo(confusionMatrixList):
    accList = getAccList(confusionMatrixList)
    print(accList)

    # 准确率最高轮数
    bestepoch_index = accList.index(max(accList))
    print("Best accuracy epoch: ", bestepoch_index, ".\dAccracy: ", accList[bestepoch_index])
    # 最后一轮
    print("Last accuracy epoch: ", len(confusionMatrixList) - 1, ".\dAccracy: ", accList[-1])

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


def printAccOfSingleRecall(dirName):
    # 确保统计目录存在
    stat_dir = "./RESULT/STATISTIC"
    if not os.path.exists(stat_dir):
        os.makedirs(stat_dir)

    # 结果文件路径
    stat_file_path = os.path.join(stat_dir, dirName.split('/')[-1] + ".txt")

    # 遍历目录下的所有文件
    for filename in os.listdir(dirName):
        if filename.endswith(".txt"):  # 过滤出 result 文件
            full_path = os.path.join(dirName, filename)

            # 读取和解析文件
            confusionMatrixList = getConfusionMatrixListFromFile(full_path)

            # 只关注最后一轮的数据
            last_conf_matrix = confusionMatrixList[-1]

            # 计算准确率和召回率
            acc = accuracyOfConfusion(last_conf_matrix)
            recalls = calculate_recall(last_conf_matrix)

            # 将结果保存到文件
            with open(stat_file_path, "a") as stat_file:
                stat_file.write(f"{filename} - Accuracy: {acc}, Recalls: {recalls}\n")



def main():
    printAccOfSingleRecall(RESULT_DIR)


if __name__ == "__main__":
    main()
