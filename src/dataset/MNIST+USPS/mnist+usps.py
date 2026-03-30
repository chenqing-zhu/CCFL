from torchvision import datasets, transforms
import torch
import cv2
import numpy as np
import pickle

transform = transforms.Compose([
    transforms.Resize((32, 32)),  # 调整图像大小为32x32
    transforms.Grayscale(num_output_channels=3),  # 将灰度图转换为RGB
    transforms.ToTensor(),  # 转换为PyTorch张量
    transforms.Normalize((0,), (1/255,))  # 将像素值缩放到[0, 255]范围
])

# Download the MNIST dataset and apply transformations
train_datasets = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_datasets = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

train_loader = torch.utils.data.DataLoader(dataset=train_datasets, batch_size=64, shuffle=True)
test_loader = torch.utils.data.DataLoader(dataset=test_datasets, batch_size=64, shuffle=False)

# 检查一下输出图像的尺寸
dataiter = iter(train_loader)
images, labels = next(dataiter)
print(images.shape)  # 输出应为 torch.Size([64, 3, 32, 32])

# 将转换后的数据和标签分离
train_data = []
train_label = []
for images, labels in train_loader:
    images = images / 255.0
    train_data.append(images.numpy())
    train_label.append(labels.numpy())

test_data = []
test_label = []
for images, labels in test_loader:
    images = images / 255.0
    test_data.append(images.numpy())
    test_label.append(labels.numpy())

# 合并所有数据为一个numpy数组
train_data = np.concatenate(train_data, axis=0)
train_label = np.concatenate(train_label, axis=0)
test_data = np.concatenate(test_data, axis=0)
test_label = np.concatenate(test_label, axis=0)

# 输出数据的形状
print("训练集数据形状:", train_data.shape)
print("训练集标签形状:", train_label.shape)
print("测试集数据形状:", test_data.shape)
print("测试集标签形状:", test_label.shape)

import matplotlib.pyplot as plt

# 假设你已经有了一个图像数据，命名为image

for i in range(0, 20):
    image = train_data[i]  # 选择第一张图像作为示例

    # 使用plt.imshow显示图像
    plt.imshow(image.transpose((1, 2, 0)))  # 由于matplotlib默认使用通道为最后一个维度，因此需要转置
    plt.axis('off')  # 关闭坐标轴
    plt.show()

# 将numpy数组转换为PyTorch张量
mnist_train_data = torch.tensor(train_data, dtype=torch.float32).cuda()
mnist_train_label = torch.tensor(train_label, dtype=torch.long).cuda() # 使用dtype=torch.long表示标签是整数类型
mnist_test_data= torch.tensor(test_data, dtype=torch.float32).cuda()
mnist_test_label = torch.tensor(test_label, dtype=torch.long).cuda()



# 设置PyTorch的打印选项，将其设置为完全显示所有元素
torch.set_printoptions(threshold=float('inf'))

print(mnist_train_data[0])
print(mnist_train_label)

# 输出数据的形状
print("训练集数据形状:", train_data.shape)
print("训练集标签形状:", train_label.shape)
print("测试集数据形状:", test_data.shape)
print("测试集标签形状:", test_label.shape)

with open("/home/czhu032/projects/src/dataset/USPS/train-data.pickle", "rb") as f:
    usps_train_data = pickle.load(f)
    f.close()

with open("/home/czhu032/projects/src/dataset/USPS/test-data.pickle", "rb") as f:
    usps_test_data = pickle.load(f)
    f.close()

with open("/home/czhu032/projects/src/dataset/USPS/train-label.pickle", "rb") as f:
    usps_train_label = pickle.load(f)
    f.close()

with open("/home/czhu032/projects/src/dataset/USPS/test-label.pickle", "rb") as f:
    usps_test_label = pickle.load(f)
    f.close()



print(usps_train_data[0])
print(usps_train_label)

# 合并数据
combined_train_data = torch.cat((mnist_train_data, usps_train_data), dim=0)
combined_test_data = torch.cat((mnist_test_data, usps_test_data), dim=0)
combined_train_label = torch.cat((mnist_train_label, usps_train_label), dim=0)
combined_test_label = torch.cat((mnist_test_label, usps_test_label), dim=0)

# 打乱数据
combined_dataset_train = list(zip(combined_train_data, combined_train_label))
np.random.shuffle(combined_dataset_train)
combined_dataset_test =  list(zip(combined_test_data, combined_test_label))
np.random.shuffle(combined_dataset_test)

# 将打乱后的数据重新组合成tensor
combined_train_data, combined_train_label = zip(*combined_dataset_train)
combined_train_data = torch.stack(combined_train_data)
combined_train_label = torch.stack(combined_train_label)

combined_test_data, combined_test_label = zip(*combined_dataset_test)
combined_test_data = torch.stack(combined_test_data)
combined_test_label = torch.stack(combined_test_label)

print(combined_train_data.size(), combined_train_label.size(), combined_test_data.size(), combined_test_label.size())
print(combined_test_label)


with open('train-data.pickle', 'wb') as f:
    pickle.dump(combined_train_data, f, pickle.HIGHEST_PROTOCOL)
    f.close()

with open("test-data.pickle", "wb") as f:
    pickle.dump(combined_test_data, f, pickle.HIGHEST_PROTOCOL)
    f.close()

with open("train-label.pickle", "wb") as f:
    pickle.dump(combined_train_label, f, pickle.HIGHEST_PROTOCOL)
    f.close()

with open("test-label.pickle", "wb") as f:
    pickle.dump(combined_test_label, f, pickle.HIGHEST_PROTOCOL)
    f.close()