from src.utils import ModuleFindTool
import torch
from torch.utils.data import DataLoader
from src.model import CNN, resnet, util
import src.utils.Tools as Tools
import src.fedasync.model as model
import torch.optim as optim

class ClusterManager:
    def __init__(self, timestamp, cluster_config, train_ds, test_ds, index):
        self.history_threshold = cluster_config["history_threshold"]
        try:
            self.training_acc_bar = cluster_config["training_acc_bar"]
            self.accuracy_times_bar = cluster_config["accuracy_times_bar"]
            if isinstance(self.training_acc_bar, list):
                self.training_acc_bar = self.training_acc_bar[index]
            if isinstance(self.accuracy_times_bar, list):
                self.accuracy_times_bar = self.accuracy_times_bar[index]
        except Exception:
            self.training_acc_bar = 1
            self.accuracy_times_bar = 5
        self.remember_history = False
        if self.history_threshold > 0: # remember all the history weights
            self.remember_history = True
            self.timestamp = [timestamp]
            self.weightsList = []
        else:
            self.timestamp = timestamp
            self.weightsList = None
        self.train_ds = train_ds
        # self.test_ds = test_ds
        self.test_ds = Tools.construct_dataset_via_shards(test_ds)
        self.epoch = cluster_config["epochs"]
        if isinstance(self.epoch, list):
            self.epoch = self.epoch[index]
        self.mu = cluster_config["mu"]

    def pre_training(self, model: model.Model):
        weights, m = model.train(epoch=self.epoch, mu=self.mu, train_ds=self.train_ds, training_acc_bar=self.training_acc_bar, accuracy_times_bar=self.accuracy_times_bar)
        self.add_weights(weights)
        return weights, m

    def training(self, timestamp, weights):
        self.add_time_and_weights(timestamp, weights)

    def test_model_accuracy(self, model: model.Model):
        accuracy, _, _ = model.test(self.get_latest_weights(), self.test_ds)
        return accuracy

    def add_time(self, new_time):
        if self.remember_history:
            if len(self.timestamp) < self.history_threshold:
                self.timestamp.append(new_time)
            else:
                self.timestamp = self.timestamp[1:]
                self.timestamp.append(new_time)
        else:
            self.timestamp = new_time

    def add_weights(self, new_weights):
        if self.remember_history:
            if len(self.weightsList) < self.history_threshold:
                self.weightsList.append(new_weights)
            else:
                self.weightsList = self.weightsList[1:]
                self.weightsList.append(new_weights)
        else:
            self.weightsList = new_weights

    def add_time_and_weights(self, new_time, new_weights):
        self.add_time(new_time)
        self.add_weights(new_weights)

    def get_time_lst(self):
        return self.timestamp

    def get_latest_time(self):
        if self.remember_history:
            return self.timestamp[-1]
        else: return self.timestamp

    def get_weights_lst(self):
        return self.weightsList

    def get_weights_by_nearest_timestamp(self, timestamp):
        index = Tools.get_nearest_timestamp(timestamp, self.timestamp)
        print(index)
        return self.weightsList[index]

    def get_latest_weights(self):
        if self.remember_history:
            return self.weightsList[-1]
        else:
            return self.weightsList