import torch
from src.model import CNN, resnet, util
from src.utils import ModuleFindTool
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import src.utils.Tools as Tools
import torch.optim as optim
from src.fedasync import model
import psutil

class Client:
    def __init__(self, client_config, idx, cluster_num, cluster_version=False, client_self_just=False):
        self.cluster_version = cluster_version
        self.self_just_version = client_self_just
        self.normal = False
        self.percentage_list = []
        if self.self_just_version == False and self.cluster_version == False:
            self.normal = True
        if self.normal:
            self.local_weights = None
            self.global_weights = None
            self.dataset = None
            self.test_dataset = None
            self.appd_weights = None
        if self.self_just_version:
            self.local_weights = None
            self.global_weights = [None for i in range(cluster_num)]
            self.dataset = None
            self.test_dataset = None
            self.appd_weights = None
        if self.cluster_version:
            self.local_weights = [None for i in range(cluster_num)]
            self.global_weights = [None for i in range(cluster_num)]
            self.appd_weights = [None for i in range(cluster_num)]
            self.dataset = [None for i in range(cluster_num)]
            self.test_dataset = [None for i in range(cluster_num)]
        self.c_time = None
        self.idx = idx
        self.main_cluster = self.idx % cluster_num
        self.cluster_num = cluster_num
        self.epoch = client_config["epochs"]
        self.mu = client_config["mu"]
        self.train_dataset_index = None
        self.test_dataset_index = None

    def initialize(self, training_data_shards, testing_data_shards, timestamp, weights, model: model.Model, train_dataset_index=None, test_dataset_index=None):

        self.train_dataset_index = train_dataset_index
        self.test_dataset_index = test_dataset_index
        self.set_client_global_weight(weights)
        self.set_client_time(timestamp)
        info = ""
        if self.normal:
            dataset = Tools.construct_dataset_via_shards(training_data_shards)
            self.dataset = dataset
            local_weights, m = model.train(epoch=self.epoch, mu=0, train_ds=self.dataset, weights=weights)  # Use global weights to initialize
            info += m
            self.set_client_local_weight(local_weights)
            self.appd_weights = local_weights
            self.test_dataset = Tools.construct_dataset_via_shards(testing_data_shards)
        if self.self_just_version:
            dataset = Tools.construct_dataset_via_shards(training_data_shards)
            self.dataset = dataset
            self.percentage_list = self.no_just_get_each_cluster_percentage(model)
            local_weights, m = model.train_self_just(epoch=self.epoch, mu=self.mu, train_ds=self.dataset, weights_list=self.percentage_list, global_model_list=self.global_weights)
            info += m
            self.set_client_local_weight(local_weights)
            self.appd_weights = local_weights
            self.test_dataset = Tools.construct_dataset_via_shards(testing_data_shards)
        if self.cluster_version:
            # Input Weights should be a list
            for i in range(self.cluster_num):
                shards_train, shards_test = [], []
                for j in range(len(train_dataset_index)):
                    if i == train_dataset_index[j]:
                        shards_train.append(training_data_shards[j])
                for j in range(len(test_dataset_index)):
                    if i == test_dataset_index[j]:
                        shards_test.append(testing_data_shards[j])
                if len(shards_train) > 0:
                    train_set = Tools.construct_dataset_via_shards(shards_train)
                    self.dataset[i] = train_set
                    test_set = Tools.construct_dataset_via_shards(shards_test)
                    self.test_dataset[i] = test_set
                    self.local_weights[i], m = model.train(epoch=self.epoch, mu=0, train_ds=self.dataset[i], weights=weights[i])
                    self.appd_weights[i] = self.local_weights[i]
                    info += m
        return self.local_weights, timestamp, info

    def shallow_update(self, weights, timestamp):
        if self.normal:
            self.set_client_local_weight(weights)
            self.set_client_global_weight(weights)
            self.set_client_time(timestamp)
        if self.self_just_version:
            self.set_client_local_weight(Tools.compute_weights(weights, self.percentage_list))
            self.set_client_global_weight(weights)
            self.set_client_time(timestamp)
        if self.cluster_version:
            self.set_client_time(timestamp)
            for i in range(self.cluster_num):
                if i in self.train_dataset_index:
                    self.global_weights[i] = weights[i]
                    self.local_weights[i] = weights[i]

    def update(self, timestamp, weights, local_model: model.Model, global_model: model.Model):
        self.set_client_global_weight(weights)
        self.set_client_time(timestamp)
        info = ""
        if self.normal:
            global_model.load_weights(weights)
            # Use both global model and local model to train
            local_weights, m = local_model.train(epoch=self.epoch, mu=self.mu, train_ds=self.dataset, weights=self.local_weights, global_model=global_model)
            info += m
            self.set_client_local_weight(local_weights)
        if self.self_just_version:
            global_model.load_weights(weights)
            local_weights, m = local_model.train_self_just(epoch=self.epoch, mu=self.mu, train_ds=self.dataset,
                                                     weights_list=self.percentage_list,
                                                     global_model_list=self.global_weights)
            info += m
            self.set_client_local_weight(local_weights)
        if self.cluster_version:
            # weights should be a list
            for i in range(self.cluster_num):
                if i in self.train_dataset_index:
                    global_model.load_weights(weights[i])
                    self.local_weights[i], m = local_model.train(epoch=self.epoch, mu=self.mu, train_ds=self.dataset[i],
                                                              weights=self.local_weights[i], global_model=global_model)
                    info += m
                else:
                    self.local_weights[i] = weights[i]
        return info

    def one_run(self, training_data_shards, testing_data_shards, local_model: model.Model, global_model: model.Model, train_dataset_index=None, test_dataset_index=None, fine_tuning=False):
        self.train_dataset_index = train_dataset_index
        self.test_dataset_index = test_dataset_index
        info = ""
        if global_model == None:
            dataset = Tools.construct_dataset_via_shards(training_data_shards)
            self.dataset = dataset
            local_weights, m = local_model.train(
                epoch=self.epoch,
                mu = 0,
                train_ds=self.dataset,
                weights=self.local_weights
            )
            self.local_weights = local_weights
            return m
        # Use local model and global model
        if self.self_just_version:
            dataset = Tools.construct_dataset_via_shards(training_data_shards)
            self.dataset = dataset
            self.percentage_list = self.no_just_get_each_cluster_percentage(local_model)
            if fine_tuning == False:
                # local_weights, m = local_model.train(epoch=self.epoch, mu=self.mu, train_ds=self.dataset, weights=self.appd_weights, global_model=global_model)
                local_weights, m = local_model.train_self_just(epoch=self.epoch, mu=self.mu, train_ds=self.dataset,
                                                               weights_list=self.percentage_list,
                                                               global_model_list=self.global_weights)
                info += m
                self.appd_weights = local_weights
            else:
                local_weights, m = local_model.train_self_just(epoch=self.epoch, mu=self.mu, train_ds=self.dataset,
                                                               weights_list=self.percentage_list,
                                                               global_model_list=self.global_weights)
                info += m
                self.appd_weights = local_weights
            self.set_client_local_weight(local_weights)
            self.test_dataset = Tools.construct_dataset_via_shards(testing_data_shards)
        if self.normal:
            global_model.load_weights(self.global_weights)
            dataset = Tools.construct_dataset_via_shards(training_data_shards)
            self.dataset = dataset
            if fine_tuning == False:
                # local_weights, m = local_model.train(epoch=self.epoch, mu=self.mu, train_ds=self.dataset, weights=self.appd_weights, global_model=global_model)
                local_weights, m = local_model.train(epoch=self.epoch, mu=self.mu, train_ds=self.dataset,
                                                     weights=self.global_weights, global_model=global_model)
                info += m
                self.appd_weights = local_weights
            else:
                local_weights, m = local_model.train(epoch=self.epoch, mu=self.mu, train_ds=self.dataset,
                                                     weights=self.local_weights, global_model=global_model)
                info += m
                self.appd_weights = local_weights
            self.set_client_local_weight(local_weights)
            self.test_dataset = Tools.construct_dataset_via_shards(testing_data_shards)


        if self.cluster_version:
            for i in range(self.cluster_num):
                shards_train, shards_test = [], []
                for j in range(len(train_dataset_index)):
                    if i == train_dataset_index[j]:
                        shards_train.append(training_data_shards[j])
                for j in range(len(test_dataset_index)):
                    if i == test_dataset_index[j]:
                        shards_test.append(testing_data_shards[j])
                if len(shards_train) > 0:
                    train_set = Tools.construct_dataset_via_shards(shards_train)
                    self.dataset[i] = train_set
                    test_set = Tools.construct_dataset_via_shards(shards_test)
                    self.test_dataset[i] = test_set
                    global_model.load_weights(self.global_weights[i])
                    if fine_tuning:
                        self.local_weights[i], m = local_model.train(epoch=self.epoch, mu=self.mu, train_ds=self.dataset[i], weights=self.local_weights[i], global_model=global_model)
                    else:
                        self.local_weights[i], m = local_model.train(epoch=self.epoch, mu=self.mu,
                                                                     train_ds=self.dataset[i],
                                                                     weights=self.global_weights[i], global_model=global_model)
                    info += m
                    self.appd_weights[i] = self.local_weights[i]
        # return info

    def test(self, model: model.Model):
        if not self.cluster_version:
            accuracy, _, _ = model.test(self.get_client_local_weight(), self.test_dataset)
        else:
            accuracy = []
            for i in range(self.cluster_num):
                if i in self.train_dataset_index:
                    acc, _, _ = model.test(self.get_client_local_weight(i), self.test_dataset[i])
                    accuracy.append(acc)
                else:
                    accuracy.append(-1)
        return accuracy

    def set_client_global_weight(self, weights):
        self.global_weights = weights

    def set_client_local_weight(self, weights):
        self.local_weights = weights

    def get_client_local_weight(self, i=-1):
        if i == -1:
            return self.local_weights
        else:
            return self.local_weights[i]

    def set_client_time(self, timestamp):
        self.c_time = timestamp

    def get_client_time(self):
        return self.c_time

    def get_main_cluster(self):
        return self.main_cluster

    def get_local_dataset_index(self):
        local_dataset_index_dict = dict()
        for idx in self.train_dataset_index:
            if idx not in local_dataset_index_dict.keys():
                local_dataset_index_dict[idx] = 1
            else:
                local_dataset_index_dict[idx] += 1
        propotion_lst = []
        message = ""
        for i in range(self.cluster_num):
            if i in local_dataset_index_dict.keys():
                propotion_lst.append(local_dataset_index_dict[i]/len(self.train_dataset_index))
                message += "cluster {0}: {1} shards. || ".format(i, local_dataset_index_dict[i])
            else:
                propotion_lst.append(0)
        message += "\n"
        return propotion_lst, message

    def no_just_get_each_cluster_percentage(self, model):
        return model.compute_ratio_percentage(self.global_weights, self.dataset)

