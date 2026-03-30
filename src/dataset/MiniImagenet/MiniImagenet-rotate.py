import torch
from torchvision import transforms
import csv
import cv2
import numpy as np
import pickle

def trans(img):
    tran = transforms.Compose([
        transforms.ToTensor()
    ])
    new = tran(img)*255
    new = new.permute(1,2,0)
    return new


def getMiniDataset(csv_path, img_path):

    img_paths = []
    img_label_text = []
    with open(csv_path, 'r') as csvfile:
        reader = csv.reader(csvfile)
        i = 0
        for row in reader:
            if i == 0:
                i += 1
                continue
            img_paths.append(row[1])
            img_label_text.append(row[2])

    labels_text = list(set(img_label_text))
    dict_label = {}
    for i in range(len(labels_text)):
        dict_label[labels_text[i]] = i
    img_label = []
    for l in img_label_text:
        img_label.append(dict_label[l])

    total_num = len(img_paths)

    lst_img0, lst_img1, lst_img2, lst_img3 = [], [], [], []

    for i in range(total_num):

        print(i)

        imgpath, target = img_paths[i], img_label[i]

        imgpath = img_path + imgpath

        image = cv2.imread(imgpath)
        image = cv2.resize(image, (42, 42))

        lp1 = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
        lp2 = cv2.rotate(image, cv2.ROTATE_180)
        lp3 = cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)

        if i == 1:
            cv2.imwrite("jpgs/111.jpg", image)
            cv2.imwrite("jpgs/222.jpg", lp1)
            cv2.imwrite("jpgs/333.jpg", lp2)
            cv2.imwrite("jpgs/444.jpg", lp3)

        img0 = trans(image)
        img1 = trans(lp1)
        img2 = trans(lp2)
        img3 = trans(lp3)

        lst_img0.append(img0)
        lst_img1.append(img1)
        lst_img2.append(img2)
        lst_img3.append(img3)


    return lst_img0, lst_img1, lst_img2, lst_img3, img_label

if __name__ == '__main__':
    train0, train1, train2, train3, train_labels = getMiniDataset("new_train.csv", "MiniImagenet_images/")
    test0, test1, test2, test3, test_labels = getMiniDataset("new_val.csv", "MiniImagenet_images/")

    train_0 = torch.tensor(np.array([item.cpu().detach().numpy() for item in train0])).cuda()
    train_1 = torch.tensor(np.array([item.cpu().detach().numpy() for item in train1])).cuda()
    train_2 = torch.tensor(np.array([item.cpu().detach().numpy() for item in train2])).cuda()
    train_3 = torch.tensor(np.array([item.cpu().detach().numpy() for item in train3])).cuda()

    with open('train-data.pickle', 'wb') as f:
        pickle.dump(train_0, f, pickle.HIGHEST_PROTOCOL)
        f.close()

    with open('train-data-90.pickle', 'wb') as f:
        pickle.dump(train_1, f, pickle.HIGHEST_PROTOCOL)
        f.close()

    with open('train-data-180.pickle', 'wb') as f:
        pickle.dump(train_2, f, pickle.HIGHEST_PROTOCOL)
        f.close()

    with open('train-data-270.pickle', 'wb') as f:
        pickle.dump(train_3, f, pickle.HIGHEST_PROTOCOL)
        f.close()

    test_0 = torch.tensor(np.array([item.cpu().detach().numpy() for item in test0])).cuda()
    test_1 = torch.tensor(np.array([item.cpu().detach().numpy() for item in test1])).cuda()
    test_2 = torch.tensor(np.array([item.cpu().detach().numpy() for item in test2])).cuda()
    test_3 = torch.tensor(np.array([item.cpu().detach().numpy() for item in test3])).cuda()

    with open('test-data.pickle', 'wb') as f:
        pickle.dump(test_0, f, pickle.HIGHEST_PROTOCOL)
        f.close()

    with open('test-data-90.pickle', 'wb') as f:
        pickle.dump(test_1, f, pickle.HIGHEST_PROTOCOL)
        f.close()

    with open('test-data-180.pickle', 'wb') as f:
        pickle.dump(test_2, f, pickle.HIGHEST_PROTOCOL)
        f.close()

    with open('test-data-270.pickle', 'wb') as f:
        pickle.dump(test_3, f, pickle.HIGHEST_PROTOCOL)
        f.close()

    with open('train-label.pickle', 'wb') as f:
        pickle.dump(train_labels, f, pickle.HIGHEST_PROTOCOL)
        f.close()

    with open('test-label.pickle', 'wb') as f:
        pickle.dump(test_labels, f, pickle.HIGHEST_PROTOCOL)
        f.close()
