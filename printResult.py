import os
import numpy as np
import re
import matplotlib.pyplot as plt
from datetime import datetime


RESULT_DIR = "RESULT/20240905/WMCTS_MNIST_CNN_0404"

FIGDIR = "./FIGURE/"

def parse_confusion_matrix(matrix_str: str):
    matrix_str = re.sub(r'(?<!\]),\n(?!])', ', ', matrix_str)
    matrix_str = matrix_str.replace("tensor(", "").replace("[", "").replace("]", "").replace(")", "").strip()
    rows = matrix_str.split('\n')
    matrix = []
    for row in rows:
        matrix.append([float(cell) for cell in row.strip().split(',') if cell])
    return matrix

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

    return ConfusionMatrixListO

# 从文件获得测试混淆矩阵列表
def getConfusionMatrixListFromFile(filename):
    with open(filename, "r") as f:
        content = f.read()
        epochs = [x for x in re.split(r'Epoch \d+', content)[1:] if x != '']

    return getConfusionMatrixList(epochs)

def getConfusionMatrixList(epochs):
    confusionMatrixList = []
    for content in epochs:
        ConfusionMatrix = getConfusionMatrix(content)[0]
        confusionMatrixList.append(ConfusionMatrix)
    return confusionMatrixList

def calculate_recall(matrix):
    recalls = []
    for i in range(len(matrix)):
        tp = matrix[i][i]
        fn = sum(matrix[i]) - tp
        recall = tp / (tp + fn)
        recalls.append(recall)
    return recalls

def calculate_precision(matrix):
    precisions = []
    for i in range(len(matrix)):
        tp = matrix[i][i]
        fp = sum([matrix[j][i] for j in range(len(matrix))]) - tp
        precision = tp / (tp + fp) if (tp + fp) != 0 else 0
        precisions.append(precision)
    return precisions


def printAccOfSingleRecall(dirName):
    # 确保统计目录存在
    stat_dir = "./RESULT/STATISTIC"
    if not os.path.exists(stat_dir):
        os.makedirs(stat_dir)

    # 结果文件路径
    stat_file_path = os.path.join(stat_dir, dirName.split('/')[-1] + ".txt")
    
    # 获取并排序目录下的所有文件
    file_list = sorted([f for f in os.listdir(dirName) if f.endswith(".txt")])

    # 打开文件并清空内容
    with open(stat_file_path, "w") as stat_file:
        # 遍历目录下的所有文件
        for filename in file_list:
            if filename.endswith(".txt"):  # 过滤出 result 文件
                full_path = os.path.join(dirName, filename)

                # 读取和解析文件
                confusionMatrixList = getConfusionMatrixListFromFile(full_path)

                # 只关注最后一轮的数据
                last_conf_matrix = confusionMatrixList[-1]

                # 计算准确率和召回率
                acc = accuracyOfConfusion(last_conf_matrix)
                recalls = calculate_recall(last_conf_matrix)
                precisions = calculate_precision(last_conf_matrix)
                f1s = [2 * precision * recall / (precision + recall) if precision + recall != 0 else 0 for precision, recall in zip(precisions, recalls)]

                # 将结果格式化并保存到文件
                stat_file.write(f"{filename}:\n")
                stat_file.write(f"  Accuracy   : {acc:.3f}\n")
                stat_file.write(f"  Recalls    : {[f'{recall:.3f}' for recall in recalls]}\n")
                stat_file.write(f"  Precisions : {[f'{precision:.3f}' for precision in precisions]}\n")
                stat_file.write(f"  F1s        : {[f'{f1:.3f}' for f1 in f1s]}\n\n")



def main():
    printAccOfSingleRecall(RESULT_DIR)


if __name__ == "__main__":
    main()
