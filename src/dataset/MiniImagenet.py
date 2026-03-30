import os
os.environ["CUDA_VISIBLE_DEVICES"] = "3"

import numpy as np
from torch.utils.data import TensorDataset
import torch
import copy
import pickle

class MiniImagenet:
    def __init__(self, cluster_num):

        train_datasets_list = []  # 0, 90, 180, 270
        test_datasets_list = []  # 0, 90, 180, 270

        self.train_data_list = []
        self.test_data_list = []

        self.pretraining_data_list = []
        self.client_data_list = []
        self.validation_data_list = []
        self.test_data_list = []


        with open("../dataset/MiniImagenet/train-data.pickle", "rb") as f:
            train_datasets_list.append(pickle.load(f))
            f.close()

        if cluster_num % 8 == 0:
            with open("../dataset/MiniImagenet/train-data-45.pickle", "rb") as f:
                train_datasets_list.append(pickle.load(f))
                f.close()

        if cluster_num % 6 == 0:
            with open("../dataset/MiniImagenet/train-data-60.pickle", "rb") as f:
                train_datasets_list.append(pickle.load(f))
                f.close()

        if cluster_num % 4 == 0:
            with open("../dataset/MiniImagenet/train-data-90.pickle", "rb") as f:
                train_datasets_list.append(pickle.load(f))
                f.close()

        if cluster_num % 3 == 0:
            with open("../dataset/MiniImagenet/train-data-120.pickle", "rb") as f:
                train_datasets_list.append(pickle.load(f))
                f.close()

        if cluster_num % 8 == 0:
            with open("../dataset/MiniImagenet/train-data-135.pickle", "rb") as f:
                train_datasets_list.append(pickle.load(f))
                f.close()

        if cluster_num % 2 == 0:
            with open("../dataset/MiniImagenet/train-data-180.pickle", "rb") as f:
                train_datasets_list.append(pickle.load(f))
                f.close()

        if cluster_num % 8 == 0:
            with open("../dataset/MiniImagenet/train-data-225.pickle", "rb") as f:
                train_datasets_list.append(pickle.load(f))
                f.close()

        if cluster_num % 3 == 0:
            with open("../dataset/MiniImagenet/train-data-240.pickle", "rb") as f:
                train_datasets_list.append(pickle.load(f))
                f.close()

        if cluster_num % 4 == 0:
            with open("../dataset/MiniImagenet/train-data-270.pickle", "rb") as f:
                train_datasets_list.append(pickle.load(f))
                f.close()

        if cluster_num % 6 == 0:
            with open("../dataset/MiniImagenet/train-data-300.pickle", "rb") as f:
                train_datasets_list.append(pickle.load(f))
                f.close()

        if cluster_num % 8 == 0:
            with open("../dataset/MiniImagenet/train-data-315.pickle", "rb") as f:
                train_datasets_list.append(pickle.load(f))
                f.close()

        with open("../dataset/MiniImagenet/test-data.pickle", "rb") as f:
            test_datasets_list.append(pickle.load(f))
            f.close()

        if cluster_num % 8 == 0:
            with open("../dataset/MiniImagenet/test-data-45.pickle", "rb") as f:
                test_datasets_list.append(pickle.load(f))
                f.close()

        if cluster_num % 6 == 0:
            with open("../dataset/MiniImagenet/test-data-60.pickle", "rb") as f:
                test_datasets_list.append(pickle.load(f))
                f.close()

        if cluster_num % 4 == 0:
            with open("../dataset/MiniImagenet/test-data-90.pickle", "rb") as f:
                test_datasets_list.append(pickle.load(f))
                f.close()

        if cluster_num % 3 == 0:
            with open("../dataset/MiniImagenet/test-data-120.pickle", "rb") as f:
                test_datasets_list.append(pickle.load(f))
                f.close()

        if cluster_num % 8 == 0:
            with open("../dataset/MiniImagenet/test-data-135.pickle", "rb") as f:
                test_datasets_list.append(pickle.load(f))
                f.close()

        if cluster_num % 2 == 0:
            with open("../dataset/MiniImagenet/test-data-180.pickle", "rb") as f:
                test_datasets_list.append(pickle.load(f))
                f.close()

        if cluster_num % 8 == 0:
            with open("../dataset/MiniImagenet/test-data-225.pickle", "rb") as f:
                test_datasets_list.append(pickle.load(f))
                f.close()

        if cluster_num % 3 == 0:
            with open("../dataset/MiniImagenet/test-data-240.pickle", "rb") as f:
                test_datasets_list.append(pickle.load(f))
                f.close()

        if cluster_num % 4 == 0:
            with open("../dataset/MiniImagenet/test-data-270.pickle", "rb") as f:
                test_datasets_list.append(pickle.load(f))
                f.close()

        if cluster_num % 6 == 0:
            with open("../dataset/MiniImagenet/test-data-300.pickle", "rb") as f:
                test_datasets_list.append(pickle.load(f))
                f.close()

        if cluster_num % 8 == 0:
            with open("../dataset/MiniImagenet/test-data-315.pickle", "rb") as f:
                test_datasets_list.append(pickle.load(f))
                f.close()

        with open("../dataset/MiniImagenet/train-label.pickle", "rb") as f:
            train_labels = pickle.load(f)
            f.close()

        with open("../dataset/MiniImagenet/test-label.pickle", "rb") as f:
            test_labels = pickle.load(f)
            f.close()

        np.random.seed(10086)
        for m in range(len(train_datasets_list)):

            train_data = train_datasets_list[m]
            test_data = test_datasets_list[m]

            new_train_data = copy.deepcopy(train_data)
            new_train_data = new_train_data.permute(0, 3, 1, 2)
            new_test_data = copy.deepcopy(test_data)
            new_test_data = new_test_data.permute(0, 3, 1, 2)
            new_train_labels = np.array(train_labels)
            new_test_labels = np.array(test_labels)

            train_data_size = new_train_data.shape[0]
            order = np.arange(train_data_size)
            np.random.shuffle(order)
            new_train_data = new_train_data[order]
            new_train_labels = new_train_labels[order]

            test_data_size = new_test_data.shape[0]
            order = np.arange(test_data_size)
            np.random.shuffle(order)
            new_test_data = new_test_data[order]
            new_test_labels = new_test_labels[order]

            # Data separation
            '''
            For each cluster, 10% images for pre-training. (8000)
            Remaining 40000 images, separate into 54 shards for client training, each with 1000 images.
            Testing set: each 3000 image for server evaluaion.
            '''

            # pretraining data
            pretraining_size = 20000
            self.pretraining_data_list.append(
                TensorDataset(torch.tensor(new_train_data[:pretraining_size]), torch.tensor(new_train_labels[:pretraining_size])))

            # client data
            start = pretraining_size
            client_data = []
            for i in range(int((train_data_size-start)/100)):
                client_data.append(
                    TensorDataset(torch.tensor(new_train_data[start:start+100]), torch.tensor(new_train_labels[start:start+100])))
                start += 100

            self.client_data_list.append(client_data)

            # validation data
            validation_size = 3000
            self.validation_data_list.append(
                TensorDataset(torch.tensor(new_test_data[:validation_size]), torch.tensor(new_test_labels[:validation_size]))
            )

            # test data is split into 1000 samples a shard
            start = validation_size
            test_this_rotate = []
            for i in range(int((test_data_size-start)/100)):
                test_this_rotate.append(
                    TensorDataset(torch.tensor(new_test_data[start:start + 100]), torch.tensor(new_test_labels[start:start + 100])))
                start += 100
            self.test_data_list.append(test_this_rotate)

            # self.train_data_list.append(TensorDataset(torch.tensor(new_train_data), torch.tensor(new_train_labels)))
            # self.test_data_list.append(TensorDataset(torch.tensor(new_test_data), torch.tensor(new_test_labels)))

    def get_test_dataset(self):
        return self.test_data_list

    def get_pretrained_data(self):
        return self.pretraining_data_list

    def get_client_data(self):
        return self.client_data_list

    def get_validation_data(self):
        return self.validation_data_list

    # def get_train_dataset(self):
    #     return self.train_data_list


if __name__ == "__main__":
    fmnist = MiniImagenet(2)
    print(len(fmnist.get_pretrained_data()[0]))
    print(len(fmnist.get_test_dataset()[0]))
    print(len(fmnist.get_pretrained_data()[0]))
    # print(fmnist.get_pretrained_data()[0][0][0].shape)
    # print(fmnist.get_pretrained_data()[0][0][0].is_contiguous(memory_format=torch.contiguous_format))




