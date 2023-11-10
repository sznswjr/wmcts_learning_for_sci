import os

METHOD = "WMCTS"
# METHOD = "SOSR"

DATASET = "MNIST"
MODEL = "CNN"
LR = "0.000002"
EPSILON = "1e-3"
EPOCHS = "100"
DELTA = "10"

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
    weight = ['1'] * 10
    weight[i] = '5'
    config_content = template.format(method=METHOD, weight=','.join(weight), filename=DATASET+"-"+MODEL+"-CLASS-"+str(i), model=MODEL, dataset = DATASET, lr = LR, ifopt = "True", epsilon = EPSILON, epochs = EPOCHS, delta = DELTA)

    # 保存到文件
    with open(f"CONFIG/" + METHOD + "_"  + DATASET + "_" +  MODEL + f"/class{i}.ini", "w") as f:
        f.write(config_content)


# 写入origin配置文件
config_content = template.format(method=METHOD, weight="1,1,1,1,1,1,1,1,1,1", filename=DATASET+"-"+MODEL+"-ORIGIN", model=MODEL, dataset = DATASET, lr = LR, ifopt = "False", epsilon = EPSILON, epochs = EPOCHS, delta = DELTA)
with open(f"CONFIG/" + METHOD + "_"  + DATASET + "_" +  MODEL + f"/origin.ini", "w") as f:
    f.write(config_content)


# 写入same配置文件
config_content = template.format(method=METHOD, weight="1,1,1,1,1,1,1,1,1,1", filename=DATASET+"-"+MODEL+"-SAME", model=MODEL, dataset = DATASET, lr = LR, ifopt = "True", epsilon = EPSILON, epochs = EPOCHS, delta = DELTA)
with open(f"CONFIG/" + METHOD + "_" + DATASET + "_" + MODEL + f"/same.ini", "w") as f:
    f.write(config_content)


print("All configuration files have been generated!")
