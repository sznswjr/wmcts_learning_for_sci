import os
import numpy as np
import re
import matplotlib.pyplot as plt


FILENAME = "./RESULT/CIFAR-CNN-CLASS-0.txt"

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

def drawRecalls(confusionMatrixList, dirName):
    if not os.path.exists(FIGDIR + dirName):
        os.makedirs(FIGDIR + dirName)

    for class_index in range(len(confusionMatrixList[0])):
        plot_recalls_over_epochs(confusionMatrixList, class_index, FIGDIR + dirName + f'/Recall-{class_index}')

def main():
    with open(FILENAME, "r") as f:
        content = f.read()
        epochs = [x for x in re.split(r'Epoch \d+', content) if x != '']

    confusionMatrixList = getConfusionMatrixList(epochs)
    accList = getAccList(confusionMatrixList)


    print(accList)

    # 准确率最高轮数
    bestepoch_index = accList.index(max(accList))

    print("Best accuracy epoch: ", bestepoch_index, ".\dAccracy: ", accList[bestepoch_index])

    # 最后一轮
    print("Last accuracy epoch: ", len(epochs) - 1, ".\dAccracy: ", accList[-1])

    # 绘图
    plt.plot(accList, marker='o')
    plt.savefig(FIGDIR + FILENAME.split('/')[-1].split('.')[0] + ".png")
    plt.close()

    drawRecalls(confusionMatrixList, FILENAME.split('/')[-1].split('.')[0])


if __name__ == "__main__":
    main()
