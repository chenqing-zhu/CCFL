from torchvision import datasets, transforms
import numpy as np
from torch.utils.data import TensorDataset
import torch
import copy
import cv2
import pickle
import imutils

train_transforms = transforms.Compose(transforms.ToTensor())
test_transforms = transforms.Compose(transforms.ToTensor())

# 获取数据集
train_datasets = datasets.FashionMNIST(root='src/data', train=True,
                                       transform=train_transforms, download=True)
test_datasets = datasets.FashionMNIST(root='src/data', train=False,
                                      transform=test_transforms, download=True)

train_data = train_datasets.data
train_labels = train_datasets.targets
test_data = test_datasets.data
test_labels = test_datasets.targets

train_data_45 = []
train_data_135 = []
train_data_225 = []
train_data_315 = []

test_data_45 = []
test_data_135 = []
test_data_225 = []
test_data_315 = []

trans = transforms.Compose([
    transforms.ToTensor()
])

for j in range(len(train_data)):
    print(j)
    img_np = train_data[j].numpy()
    img = img_np.astype(np.uint8)

    # (h, w) = img.shape[:2]
    # (cX, cY) = (w // 2, h // 2)
    # M = cv2.getRotationMatrix2D((cX, cY), 45, 1.0)
    # rotated1 = cv2.warpAffine(img, M, (w, h))

    # rotated2 = imutils.rotate(img, 45)
    # rotated3 = imutils.rotate_bound(img, 45)

    lp1 = imutils.rotate(img, 60)
    lp2 = imutils.rotate(img, 120)
    lp3 = imutils.rotate(img, 240)
    lp4 = imutils.rotate(img, 300)

    img1 = trans(lp1)[0]
    img2 = trans(lp2)[0]
    img3 = trans(lp3)[0]
    img4 = trans(lp4)[0]

    if j == 1:
        cv2.imwrite("jpgs/111.jpg", lp1)
        cv2.imwrite("jpgs/222.jpg", lp2)
        cv2.imwrite("jpgs/333.jpg", lp3)
        cv2.imwrite("jpgs/444.jpg", lp4)
    train_data_45.append(img1)
    train_data_135.append(img1)
    train_data_225.append(img3)
    train_data_315.append(img4)


for j in range(len(test_data)):
    print(j)
    img_np = test_data[j].numpy()
    img = img_np.astype(np.uint8)

    lp1 = imutils.rotate(img, 60)
    lp2 = imutils.rotate(img, 120)
    lp3 = imutils.rotate(img, 240)
    lp4 = imutils.rotate(img, 300)

    img1 = trans(lp1)[0]
    img2 = trans(lp2)[0]
    img3 = trans(lp3)[0]
    img4 = trans(lp4)[0]

    test_data_45.append(img1)
    test_data_135.append(img1)
    test_data_225.append(img3)
    test_data_315.append(img4)

train_data_45 = torch.tensor(np.array([item.cpu().detach().numpy() for item in train_data_45])).cuda()
train_data_135 = torch.tensor(np.array([item.cpu().detach().numpy() for item in train_data_135])).cuda()
train_data_225 = torch.tensor(np.array([item.cpu().detach().numpy() for item in train_data_225])).cuda()
train_data_315 = torch.tensor(np.array([item.cpu().detach().numpy() for item in train_data_315])).cuda()

test_data_45 = torch.tensor(np.array([item.cpu().detach().numpy() for item in test_data_45])).cuda()
test_data_135 = torch.tensor(np.array([item.cpu().detach().numpy() for item in test_data_135])).cuda()
test_data_225 = torch.tensor(np.array([item.cpu().detach().numpy() for item in test_data_225])).cuda()
test_data_315 = torch.tensor(np.array([item.cpu().detach().numpy() for item in test_data_315])).cuda()


with open('train-data-60.pickle', 'wb') as f:
    pickle.dump(train_data_45, f, pickle.HIGHEST_PROTOCOL)
    f.close()

with open('train-data-120.pickle', 'wb') as f:
    pickle.dump(train_data_135, f, pickle.HIGHEST_PROTOCOL)
    f.close()

with open('train-data-240.pickle', 'wb') as f:
    pickle.dump(train_data_225, f, pickle.HIGHEST_PROTOCOL)
    f.close()

with open('train-data-300.pickle', 'wb') as f:
    pickle.dump(train_data_315, f, pickle.HIGHEST_PROTOCOL)
    f.close()

with open('test-data-60.pickle', 'wb') as f:
    pickle.dump(test_data_45, f, pickle.HIGHEST_PROTOCOL)
    f.close()

with open('test-data-120.pickle', 'wb') as f:
    pickle.dump(test_data_135, f, pickle.HIGHEST_PROTOCOL)
    f.close()

with open('test-data-240.pickle', 'wb') as f:
    pickle.dump(test_data_225, f, pickle.HIGHEST_PROTOCOL)
    f.close()

with open('test-data-300.pickle', 'wb') as f:
    pickle.dump(test_data_315, f, pickle.HIGHEST_PROTOCOL)
    f.close()