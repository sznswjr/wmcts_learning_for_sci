# WMCTS多分类器训练方法

初次运行：
python train-origin.py --download
这个命令会先下载MNIST数据集，再进行训练

若不需要下载数据集，直接
python train-origin.py

训练轮数、权重调节在train-origin.py
epsilon设置在functional_user_define.py

后续将优化参数调节方式
