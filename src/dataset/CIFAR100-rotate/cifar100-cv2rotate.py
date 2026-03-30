from torchvision import datasets, transforms
import numpy as np
from torch.utils.data import TensorDataset
import torch
import copy
import cv2
import pickle

train_transforms = transforms.Compose(transforms.ToTensor())
test_transforms = transforms.Compose(transforms.ToTensor())

# 获取数据集
train_datasets = datasets.CIFAR100(root='data', train=True,
                                       transform=train_transforms, download=True)
test_datasets = datasets.CIFAR100(root='data', train=False,
                                      transform=test_transforms, download=True)

train_data = train_datasets.data
print(train_data.shape)
train_labels = train_datasets.targets
test_data = test_datasets.data
test_labels = test_datasets.targets

train_data_original = []
train_data_90 = []
train_data_180 = []
train_data_270 = []

test_data_original = []
test_data_90 = []
test_data_180 = []
test_data_270 = []


def trans(img):
    tran = transforms.Compose([
        transforms.ToTensor()
    ])
    new = tran(img)*255
    new = new.permute(1,2,0)
    return new

for j in range(len(train_data)):
    print(j)
    print(train_data[j].shape)
    img_np = train_data[j]
    img = img_np.astype(np.uint8)
    lp1 = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    lp2 = cv2.rotate(img, cv2.ROTATE_180)
    lp3 = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)

    img_original = trans(img)
    img1 = trans(lp1)
    img2 = trans(lp2)
    img3 = trans(lp3)

    # if j <= 3:
    #     unloader = transforms.ToPILImage()
    #     image1 = img1.cpu().clone()  # clone the tensor
    #     image1 = unloader(image1)
    #     image1.save(str(j) + '-90-train.jpg')
    #     image2 = img2.cpu().clone()  # clone the tensor
    #     image2 = unloader(image2)
    #     image2.save(str(j) + '-180-train.jpg')
    #     image3 = img3.cpu().clone()  # clone the tensor
    #     image3 = unloader(image3)
    #     image3.save(str(j) + '-270-train.jpg')
    train_data_original.append(img_original)
    train_data_90.append(img1)
    train_data_180.append(img2)
    train_data_270.append(img3)

for j in range(len(test_data)):
    print(j)
    img_np = test_data[j]
    img = img_np.astype(np.uint8)
    lp1 = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    lp2 = cv2.rotate(img, cv2.ROTATE_180)
    lp3 = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)

    img_original = trans(img)
    img1 = trans(lp1)
    img2 = trans(lp2)
    img3 = trans(lp3)

    # if j <= 3:
    #     unloader = transforms.ToPILImage()
    #     image1 = img1.cpu().clone()  # clone the tensor
    #     image1 = unloader(image1)
    #     image1.save(str(j) + '-90-test.jpg')
    #     image2 = img2.cpu().clone()  # clone the tensor
    #     image2 = unloader(image2)
    #     image2.save(str(j) + '-180-test.jpg')
    #     image3 = img3.cpu().clone()  # clone the tensor
    #     image3 = unloader(image3)
    #     image3.save(str(j) + '-270-test.jpg')
    test_data_original.append(img_original)
    test_data_90.append(img1)
    test_data_180.append(img2)
    test_data_270.append(img3)

print(len(train_data_original))
train_data_original = torch.tensor(np.array([item.cpu().detach().numpy() for item in train_data_original])).cuda()
print(len(train_data_original))
train_data_90 = torch.tensor(np.array([item.cpu().detach().numpy() for item in train_data_90])).cuda()
train_data_180 = torch.tensor(np.array([item.cpu().detach().numpy() for item in train_data_180])).cuda()
train_data_270 = torch.tensor(np.array([item.cpu().detach().numpy() for item in train_data_270])).cuda()

test_data_original = torch.tensor(np.array([item.cpu().detach().numpy() for item in test_data_original])).cuda()
test_data_90 = torch.tensor(np.array([item.cpu().detach().numpy() for item in test_data_90])).cuda()
test_data_180 = torch.tensor(np.array([item.cpu().detach().numpy() for item in test_data_180])).cuda()
test_data_270 = torch.tensor(np.array([item.cpu().detach().numpy() for item in test_data_270])).cuda()


with open('train-data.pickle', 'wb') as f:
    pickle.dump(train_data_original, f, pickle.HIGHEST_PROTOCOL)
    f.close()

with open('train-data-90.pickle', 'wb') as f:
    pickle.dump(train_data_90, f, pickle.HIGHEST_PROTOCOL)
    f.close()

with open('train-data-180.pickle', 'wb') as f:
    pickle.dump(train_data_180, f, pickle.HIGHEST_PROTOCOL)
    f.close()

with open('train-data-270.pickle', 'wb') as f:
    pickle.dump(train_data_270, f, pickle.HIGHEST_PROTOCOL)
    f.close()

with open('test-data.pickle', 'wb') as f:
    pickle.dump(test_data_original, f, pickle.HIGHEST_PROTOCOL)
    f.close()

with open('test-data-90.pickle', 'wb') as f:
    pickle.dump(test_data_90, f, pickle.HIGHEST_PROTOCOL)
    f.close()

with open('test-data-180.pickle', 'wb') as f:
    pickle.dump(test_data_180, f, pickle.HIGHEST_PROTOCOL)
    f.close()

with open('test-data-270.pickle', 'wb') as f:
    pickle.dump(test_data_270, f, pickle.HIGHEST_PROTOCOL)
    f.close()

with open('train-label.pickle', 'wb') as f:
    pickle.dump(train_labels, f, pickle.HIGHEST_PROTOCOL)
    f.close()

with open('test-label.pickle', 'wb') as f:
    pickle.dump(test_labels, f, pickle.HIGHEST_PROTOCOL)
    f.close()