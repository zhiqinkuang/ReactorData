from MK_MMD import MKMMD
import numpy as np
import random

random.seed(42)


# 创建两个数据分布的样本
data1 = np.load('label1.npy', allow_pickle=True).item()
source_np = data1['x']
data2 = np.load('label3.npy', allow_pickle=True).item()
target_np = data2['x']


source_last_row = source_np[-1, :]
target_last_row = target_np[-1, :]


MK_MMD,weights,kernel = MKMMD().predict(source_last_row, target_last_row)

print('MK_MMD : ',MK_MMD)
print('weights of kernels:',weights)
print('the kernel is :',kernel)