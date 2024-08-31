import numpy as np
import re

# 解析混淆矩阵
def parse_confusion_matrix(matrix_str: str):
    matrix_str = re.sub(r'(?<!\]),\n(?!])', ', ', matrix_str)
    matrix_str = matrix_str.replace("tensor(", "").replace("[", "").replace("]", "").replace(")", "").strip()
    rows = matrix_str.split('\n')
    matrix = []
    for row in rows:
        matrix.append([float(cell) for cell in row.strip().split(',') if cell])
    return np.array(matrix)

# 计算单分类精确率
def single_precision(ConfusionMatrix):
    precisions = []
    for i in range(len(ConfusionMatrix)):
        col_sum = np.sum(ConfusionMatrix[:, i])
        precision = ConfusionMatrix[i][i] / col_sum if col_sum > 0 else 0
        precisions.append(precision)
    return precisions

# 计算单分类召回率
def single_recall(ConfusionMatrix):
    recalls = []
    for i in range(len(ConfusionMatrix)):
        row_sum = np.sum(ConfusionMatrix[i, :])
        recall = ConfusionMatrix[i][i] / row_sum if row_sum > 0 else 0
        recalls.append(recall)
    return recalls

# 计算单分类F1值
def single_f1(ConfusionMatrix):
    precisions = single_precision(ConfusionMatrix)
    recalls = single_recall(ConfusionMatrix)
    f1_scores = []
    for precision, recall in zip(precisions, recalls):
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        f1_scores.append(f1)
    return f1_scores

# 计算微平均精确率
def micro_precision(ConfusionMatrix):
    tp = np.trace(ConfusionMatrix)
    fp = np.sum(ConfusionMatrix) - tp
    return tp / (tp + fp) if (tp + fp) > 0 else 0

# 计算微平均召回率
def micro_recall(ConfusionMatrix):
    tp = np.trace(ConfusionMatrix)
    fn = np.sum(ConfusionMatrix) - tp
    return tp / (tp + fn) if (tp + fn) > 0 else 0

# 计算微平均F1值
def micro_f1(ConfusionMatrix):
    precision = micro_precision(ConfusionMatrix)
    recall = micro_recall(ConfusionMatrix)
    return 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

# 计算宏平均精确率
def macro_precision(ConfusionMatrix):
    precisions = single_precision(ConfusionMatrix)
    return np.mean(precisions)

# 计算宏平均召回率
def macro_recall(ConfusionMatrix):
    recalls = single_recall(ConfusionMatrix)
    return np.mean(recalls)

# 计算宏平均F1值
def macro_f1(ConfusionMatrix):
    f1_scores = single_f1(ConfusionMatrix)
    return np.mean(f1_scores)

# 打印模型指标
def print_model_metrics(ConfusionMatrix):
    print("Micro Precision: {:.4f}".format(micro_precision(ConfusionMatrix)))
    print("Micro Recall: {:.4f}".format(micro_recall(ConfusionMatrix)))
    print("Micro F1: {:.4f}".format(micro_f1(ConfusionMatrix)))
    print("Macro Precision: {:.4f}".format(macro_precision(ConfusionMatrix)))
    print("Macro Recall: {:.4f}".format(macro_recall(ConfusionMatrix)))
    print("Macro F1: {:.4f}".format(macro_f1(ConfusionMatrix)))

# 主函数读取文件并计算指标
def main():
    filename = "./RESULT/WMCTS_MNIST_CNN_0616/MNIST-CNN-CLASS-9-8-5.txt"
    
    with open(filename, "r") as file:
        content = file.read()
    
    confusion_matrix_str = re.findall(r"\n(tensor\(.+?\))", content, re.DOTALL)[1]  # 选择第2个混淆矩阵
    ConfusionMatrix = parse_confusion_matrix(confusion_matrix_str)
    
    print_model_metrics(ConfusionMatrix)

if __name__ == "__main__":
    main()
