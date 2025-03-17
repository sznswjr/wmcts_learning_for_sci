SCCPT（原WMCTS）训练方法

中途进行过很多次增量迭代，代码冗余量较大，可自行阅读修改

- configGen.py: 生成配置文件
- train-origin.py: 进行训练，需要添加参数指定配置文件，如`python train-origin.py --config ./CONFIG/MNIST_CNN/class0.ini`
- dataHandle.py, methodCompare.py, precision_and_f1.py, printResult.py: 对结果文件进行评价指标的计算和绘制，供参考

- loss_user_define.py, functional_user_define.py: 自定义损失函数，包括SCCPT方法的优化交叉熵损失函数和SOSR损失函数
