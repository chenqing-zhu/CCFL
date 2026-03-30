import pickle
import numpy as np
import torch
from torch.utils.data import TensorDataset

class DigitRecognitionDataset():
    def __init__(self):
        with open("../dataset/MNIST+USPS/train-data.pickle", "rb") as f:
            self.mu_train_data = pickle.load(f)
            f.close()

        with open("../dataset/MNIST+USPS/test-data.pickle", "rb") as f:
            self.mu_test_data = pickle.load(f)
            f.close()

        with open("../dataset/MNIST+USPS/train-label.pickle", "rb") as f:
            self.mu_train_label = pickle.load(f)
            f.close()

        with open("../dataset/MNIST+USPS/test-label.pickle", "rb") as f:
            self.mu_test_label = pickle.load(f)
            f.close()

        with open("../dataset/SVHN/train-data.pickle", "rb") as f:
            self.svhn_train_data = pickle.load(f)
            f.close()

        with open("../dataset/SVHN/test-data.pickle", "rb") as f:
            self.svhn_test_data = pickle.load(f)
            f.close()

        with open("../dataset/SVHN/train-label.pickle", "rb") as f:
            self.svhn_train_label = pickle.load(f)
            f.close()

        with open("../dataset/SVHN/test-label.pickle", "rb") as f:
            self.svhn_test_label = pickle.load(f)
            f.close()

        with open("../dataset/CCPD/train-data.pickle", "rb") as f:
            self.ccpd_train_data = pickle.load(f)
            f.close()

        with open("../dataset/CCPD/test-data.pickle", "rb") as f:
            self.ccpd_test_data = pickle.load(f)
            f.close()

        with open("../dataset/CCPD/train-label.pickle", "rb") as f:
            self.ccpd_train_label = pickle.load(f)
            f.close()

        with open("../dataset/CCPD/test-label.pickle", "rb") as f:
            self.ccpd_test_label = pickle.load(f)
            f.close()


        self.svhn_train_data, self.svhn_train_label = data_shuffle(self.svhn_train_data, self.svhn_train_label)
        self.svhn_test_data, self.svhn_test_label = data_shuffle(self.svhn_test_data, self.svhn_test_label)

        self.mu_train_data, self.mu_train_label = data_shuffle(self.mu_train_data, self.mu_train_label)
        self.mu_test_data, self.mu_test_label = data_shuffle(self.mu_test_data, self.mu_test_label)

        self.ccpd_train_data, self.ccpd_train_label = data_shuffle(self.ccpd_train_data, self.ccpd_train_label)
        self.ccpd_test_data, self.ccpd_test_label = data_shuffle(self.ccpd_test_data, self.ccpd_test_label)

        # MNIST+USPS: 76,000 train, 13,999 test
        # CCPD: 80000 train, 20000 test
        # SVHN: 73257 train, 26032 test

        mu_pretrain_size, svhn_pretrain_size, ccpd_pretrain_size = 2000, 10000, 2000
        self.mu_pretrain_data = make_pretrain_data(self.mu_train_data, self.mu_train_label, mu_pretrain_size)
        self.svhn_pretrain_data = make_pretrain_data(self.svhn_train_data, self.svhn_train_label, svhn_pretrain_size)
        self.ccpd_pretrain_data = make_pretrain_data(self.ccpd_train_data, self.ccpd_train_label, ccpd_pretrain_size)

        self.mu_client_train_data = make_client_training_lst(self.mu_train_data, self.mu_train_label, mu_pretrain_size)
        self.svhn_client_train_data = make_client_training_lst(self.svhn_train_data, self.svhn_train_label, svhn_pretrain_size)
        self.ccpd_client_train_data = make_client_training_lst(self.ccpd_train_data, self.ccpd_train_label, ccpd_pretrain_size)

        mu_validation_size, svhn_validation_size, ccpd_validation_size = 3000, 3000, 3000
        self.mu_validation_data = make_pretrain_data(self.mu_test_data, self.mu_test_label, mu_validation_size)
        self.svhn_validation_data = make_pretrain_data(self.svhn_test_data, self.svhn_test_label, svhn_validation_size)
        self.ccpd_validation_data = make_pretrain_data(self.ccpd_test_data, self.ccpd_test_label,ccpd_validation_size)

        self.mu_test_data = make_client_training_lst(self.mu_test_data, self.mu_test_label, mu_validation_size)
        self.svhn_test_data = make_client_training_lst(self.svhn_test_data, self.svhn_test_label, svhn_validation_size)
        self.ccpd_test_data = make_client_training_lst(self.ccpd_test_data, self.ccpd_test_label, ccpd_validation_size)

    def get_pretrain_data(self):
        return self.mu_pretrain_data, self.svhn_pretrain_data, self.ccpd_pretrain_data

    def get_client_train_data_lst(self):
        return self.mu_client_train_data, self.svhn_client_train_data, self.ccpd_client_train_data

    def get_validation_data_lst(self):
        return self.mu_validation_data, self.svhn_validation_data, self.ccpd_validation_data

    def get_test_data_lst(self):
        return self.mu_test_data, self.svhn_test_data, self.ccpd_test_data



def data_shuffle(data, label):

    order = np.arange(data.shape[0])
    np.random.shuffle(order)
    data, label = data[order], label[order]
    return data, label

def make_pretrain_data(train_data, train_label, pretraining_size):
    return  TensorDataset(torch.tensor(train_data[:pretraining_size]), torch.tensor(train_label[:pretraining_size]))

def make_client_training_lst(train_data, train_label, pretraining_size):
    start = pretraining_size
    client_data = []
    train_size = train_data.shape[0]
    epochs = int((train_size - start) / 100)
    for i in range(epochs):
        client_data.append(
            TensorDataset(torch.tensor(train_data[start:start + 100]),
                          torch.tensor(train_label[start:start + 100])))
        start += 100

    return client_data

if __name__ == "__main__":
    dataset = DigitRecognitionDataset()
    print(dataset.mu_test_data[0])
    print(dataset.svhn_test_data[0][50])