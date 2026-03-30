#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Thu Jan 19 09:55:36 2017
@author: cheers
"""

import scipy.io as sio
import matplotlib.pyplot as plt
import numpy as np
import torch
import pickle

image_size = 32
num_labels = 10


def display_data():
    print('loading Matlab data...')
    train = sio.loadmat('train_32x32.mat')
    data = train['X']
    label = train['y']
    for i in range(10):
        plt.subplot(2, 5, i + 1)
        plt.title(label[i][0])
        plt.imshow(data[..., i])
        plt.axis('off')
    plt.show()


def load_data(one_hot=False):
    train = sio.loadmat('train_32x32.mat')
    test = sio.loadmat('test_32x32.mat')

    train_data = train['X']
    train_label = train['y']
    test_data = test['X']
    test_label = test['y']

    train_data = np.swapaxes(train_data, 0, 3)
    train_data = np.swapaxes(train_data, 2, 3)
    train_data = np.swapaxes(train_data, 1, 2)
    test_data = np.swapaxes(test_data, 0, 3)
    test_data = np.swapaxes(test_data, 2, 3)
    test_data = np.swapaxes(test_data, 1, 2)

    # test_data = test_data / 255.
    # train_data = train_data / 255.

    for i in range(train_label.shape[0]):
        if train_label[i][0] == 10:
            train_label[i][0] = 0

    for i in range(test_label.shape[0]):
        if test_label[i][0] == 10:
            test_label[i][0] = 0

    if one_hot:
        train_label = (np.arange(num_labels) == train_label[:, ]).astype(np.float32)
        test_label = (np.arange(num_labels) == test_label[:, ]).astype(np.float32)

    return train_data, train_label, test_data, test_label

import cv2

def convert_to_grayscale_and_resize_batch(images_array, new_size=(28, 28)):
    num_images = images_array.shape[0]
    resized_images = np.empty((num_images, *new_size), dtype=np.uint8)
    for i in range(num_images):
        # Convert image to uint8 format
        image_uint8 = np.clip(images_array[i], 0, 255).astype(np.uint8)
        # Convert image to grayscale
        gray_image = cv2.cvtColor(image_uint8, cv2.COLOR_RGB2GRAY)
        # Resize the grayscale image
        resized_image = cv2.resize(gray_image, new_size, interpolation=cv2.INTER_LANCZOS4)
        resized_images[i] = resized_image
    return resized_images


if __name__ == '__main__':
    train_data, train_label, test_data, test_label = load_data(one_hot=False)
    display_data()

    # train_data = convert_to_grayscale_and_resize_batch(train_data)
    # test_data = convert_to_grayscale_and_resize_batch(test_data)

    train_data = torch.tensor(train_data, dtype=torch.float32).cuda()
    test_data = torch.tensor(test_data, dtype=torch.int).cuda()
    train_label = torch.tensor(train_label, dtype=torch.float32).squeeze().cuda()
    test_label = torch.tensor(test_label, dtype=torch.int).squeeze().cuda()

    train_data = train_data.float()
    test_data = test_data.float()
    # 使用 permute 函数重新排列维度
    train_data = train_data.permute(0, 3, 1, 2)
    test_data = test_data.permute(0, 3, 1, 2)
    # Normalize the tensor
    train_data = train_data / 255.0
    test_data = test_data / 255.0

    torch.set_printoptions(threshold=float('inf'))

    print(train_data.size())
    print(test_data.size())
    print(train_label.size())
    print(test_label.size())
    print(test_label)
    print(train_data[0])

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
