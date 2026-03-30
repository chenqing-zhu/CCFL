import torch
from torchvision import transforms
from PIL import Image
import os
import pickle
import numpy as np

# Directory containing your images
original_dir = "../../dataset/CCPD/CCPD_numbers"
device = torch.device("cuda:3" if torch.cuda.is_available() else "cpu")


# Define a transformation to convert images to tensors
transform = transforms.Compose([
    # transforms.Resize(28),  # Resize to 28x28
    # transforms.ToTensor()  # Convert to tensor
    transforms.Resize((32, 32)),  # 调整图像大小为32x32
    transforms.ToTensor(),  # 转换为PyTorch张量
])

# List to store the tensors
train_tensors = []
test_tensors = []
train_labels = []
test_labels = []

for i in range(10):
    print(i)
    # Iterate through each image file in the directory
    image_dir = f"{original_dir}/{i}"

    # 初始化计数器
    count_png_files = 0

    # 列出目录中的所有文件
    for filename in os.listdir(image_dir):
        # 检查文件名是否以".png"结尾
        if filename.endswith(".png"):
            count_png_files += 1
    print(count_png_files)
    train_size = int(count_png_files*0.8)

    for j in range(8000):
        # Open image using PIL
        image = Image.open(os.path.join(image_dir, f"{j}.png"))

        # Apply transformation
        image_tensor = transform(image)
        image_tensor = image_tensor.squeeze()

        # Append to the list
        train_tensors.append(image_tensor)
        train_labels.append(i)
    for j in range(8000, 10000):
        # Open image using PIL
        image = Image.open(os.path.join(image_dir, f"{j}.png"))

        # Apply transformation
        image_tensor = transform(image)
        image_tensor = image_tensor.squeeze()

        # Append to the list
        test_tensors.append(image_tensor)
        test_labels.append(i)

dataset_train = list(zip(train_tensors, train_labels))
np.random.shuffle(dataset_train)
dataset_test =  list(zip(test_tensors, test_labels))
np.random.shuffle(dataset_test)

# 将打乱后的数据重新组合成tensor
train_tensors, train_labels = zip(*dataset_train)
test_tensors, test_labels = zip(*dataset_test)

print(len(train_tensors), len(test_tensors))
# Stack the tensors into a single tensor
train_data = torch.stack(train_tensors).cuda()
print(train_data.size())
test_data = torch.stack(test_tensors).cuda()
train_label = torch.tensor(train_labels, device="cuda")
test_label = torch.tensor(test_labels, device="cuda")

# 设置PyTorch的打印选项，将其设置为完全显示所有元素
torch.set_printoptions(threshold=float('inf'))

import matplotlib.pyplot as plt

# 假设你已经有了一个图像数据，命名为image
image = np.array(train_data[12987].cpu())  # 选择第一张图像作为示例

# 使用plt.imshow显示图像
plt.imshow(image.transpose((1, 2, 0)))  # 由于matplotlib默认使用通道为最后一个维度，因此需要转置
plt.axis('off')  # 关闭坐标轴
plt.show()


# Check the shape of the tensor
print("Shape of the tensor data:", train_data.size(), train_label.size())
print(test_data.size(), test_label.size())
print(test_label)
print(train_data[7000])

with open('train-data.pickle', 'wb') as f:
    pickle.dump(train_data, f, pickle.HIGHEST_PROTOCOL)
    f.close()

with open("test-data.pickle", "wb") as f:
    pickle.dump(test_data, f, pickle.HIGHEST_PROTOCOL)
    f.close()

with open("train-label.pickle", "wb") as f:
    pickle.dump(train_label, f, pickle.HIGHEST_PROTOCOL)
    f.close()

with open("test-label.pickle", "wb") as f:
    pickle.dump(test_label, f, pickle.HIGHEST_PROTOCOL)
    f.close()