import os
import random

# 方法和模型设置
METHOD = "WMCTS"
# METHOD = "SOSR"
DATASET = "MNIST"
MODEL = "CNN"
LR = "0.000002"
EPSILON = "1e-3"
EPOCHS = "100"
DELTA = "5"

FILEPATH = "CONFIG/" + METHOD + "_"  + DATASET + "_" + MODEL

# 新增的参数x，x=1代表每个配置文件有一个标签权重为5，x=3代表每个配置文件有一个标签权重为10，两个标签权重为5
x = 3  # 设置为1时，每个类别将有一个不同的权重为5的位置
if x>1:
    FILEPATH += "_MT"

# 创建目录
if not os.path.exists("CONFIG/" + METHOD + "_" + DATASET + "_" + MODEL):
    os.makedirs("CONFIG/" + METHOD + "_" + DATASET + "_" + MODEL)

# 写入配置文件的基本模板
template = '''[METHOD]
method = {method}

[Dataset]
dataset = {dataset}
download = False

[MODEL]
model = {model}

[LOSS]
ifopt = {ifopt}
epsilon = {epsilon}
delta = {delta}

[Weight]
weight = [{weight}]

[Training]
num_epochs = {epochs}
learning_rate = {lr}

[Result]
filename = {filename}
'''

# 针对每一个类别生成相应的配置文件
for i in range(10):
    if METHOD == "SOSR":
        weight = ['1'] * 10
    else:
        weight = ['0'] * 10

    # 根据x的值设置权重
    if x == 1:
        weight[i] = '5'
        indices = [str(i)]
    elif x == 3:
        # 确保x在1到10之间
        x = max(1, min(x, 10))

        # 随机选择一个位置设置为10
        index_10 = random.choice(range(10))
        weight[index_10] = '10'

        # 从剩余的位置中随机选择两个设置为5
        indices = random.sample([idx for idx in range(10) if idx != index_10], 2)
        for idx in indices:
            weight[idx] = '5'
    else:
        # 确保x在1到10之间
        x = max(1, min(x, 10))
        
        # 随机选择x个位置设置为5
        indices = random.sample(range(10), x)
        for idx in indices:
            weight[idx] = '5'
    
    # 生成文件名
    if x==3:
        filename = DATASET + "-" + MODEL + "-CLASS-" + str(index_10) + '-' + '-'.join(str(idx) for idx in indices)
    else:
        filename = DATASET + "-" + MODEL + "-CLASS-" + '-'.join(str(idx) for idx in indices)

    config_content = template.format(method=METHOD, weight=','.join(weight), filename=filename, model=MODEL, dataset = DATASET, lr = LR, ifopt = "True", epsilon = EPSILON, epochs = EPOCHS, delta = DELTA)

    # 保存到文件
    with open(FILEPATH + f"/class{i}.ini", "w") as f:
        f.write(config_content)


# 写入origin配置文件
config_content = template.format(method=METHOD, weight="1,1,1,1,1,1,1,1,1,1", filename=DATASET+"-"+MODEL+"-ORIGIN", model=MODEL, dataset = DATASET, lr = LR, ifopt = "False", epsilon = EPSILON, epochs = EPOCHS, delta = DELTA)
with open(FILEPATH + f"/origin.ini", "w") as f:
    f.write(config_content)


# 写入same配置文件
config_content = template.format(method=METHOD, weight="1,1,1,1,1,1,1,1,1,1", filename=DATASET+"-"+MODEL+"-SAME", model=MODEL, dataset = DATASET, lr = LR, ifopt = "True", epsilon = EPSILON, epochs = EPOCHS, delta = DELTA)
with open(FILEPATH + f"/same.ini", "w") as f:
    f.write(config_content)


print("All configuration files have been generated!")
