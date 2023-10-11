import os

DATASET = "MNIST"
MODEL = "CNN"

# 创建目录
if not os.path.exists("CONFIG/" + DATASET + "_" + MODEL):
    os.makedirs("CONFIG/" + DATASET + "_" + MODEL)

# 写入配置文件的基本模板
template = '''[Dataset]
dataset = {dataset}
download = False

[MODEL]
model = {model}

[LOSS]
ifopt = True

[Weight]
weight = [{weight}]

[Training]
num_epochs = 100

[Result]
filename = {dataset}-{model}-CLASS-{index}
'''

# 针对每一个类别生成相应的配置文件
for i in range(10):
    weight = ['1'] * 10
    weight[i] = '5'
    config_content = template.format(weight=','.join(weight), index=i, model=MODEL, dataset = DATASET)

    # 保存到文件
    with open(f"CONFIG/" + DATASET + "_" +  MODEL + f"/class{i}.ini", "w") as f:
        f.write(config_content)

print("All configuration files have been generated!")
