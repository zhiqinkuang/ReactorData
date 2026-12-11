import numpy as np


data1 = np.load('label2.npy', allow_pickle=True).item()
source_np = data1['x']
data2 = np.load('label3.npy', allow_pickle=True).item()
target_np = data2['x']

# 计算欧氏距离
distance = np.linalg.norm(source_np-target_np)
print(distance)