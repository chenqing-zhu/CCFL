import math

from torch.utils.data import DataLoader
import torch
from src.model import CNN, resnet, util
from sklearn.metrics import f1_score
import numpy as np
import src.utils.Tools as Tools
import src.fedasync.model as model
from src.utils import ModuleFindTool
from sklearn.metrics import f1_score

class ValidationModel:
    def __init__(self, train_ds, label_num):
        self.train_ds_list = train_ds
        self.all_validation_data = Tools.construct_dataset_via_shards(self.train_ds_list)
        self.labels = [i for i in range(label_num)]
        self.label_num = label_num
        self.cluster_num = len(self.train_ds_list)


    def do_validation(self, client_weights, model: model.Model, cluster_weights: list, cluster_num, data_category, alpha1=0.5, alpha2=0.2):
        loss_rst = []
        loss_difference_rst = []
        rst_acc = []
        model_difference_rst = []

        if cluster_num == 2 and data_category == "CIFAR100":
            bar_loss, bar_loss_difference, bar_model_difference = 40, 0, 0
        elif cluster_num == 2 and data_category == "MiniImagenet":
            bar_loss, bar_loss_difference, bar_model_difference = 70, 0, 0
        elif cluster_num == 2 and data_category == "FashionMNIST":
            bar_loss, bar_loss_difference, bar_model_difference = 8, 0, 0
        # elif cluster_num == 3 and data_category == "FashionMNIST":
        #     bar_loss, bar_loss_difference, bar_model_difference = 8, 0, 0
        # elif cluster_num == 4 and data_category == "FashionMNIST":
        #     bar_loss, bar_loss_difference, bar_model_difference = 8, 0, 0
        elif cluster_num == 6 and data_category == "FashionMNIST":
            bar_loss, bar_loss_difference, bar_model_difference = 8, 0, 0
        else:
            bar_loss, bar_loss_difference, bar_model_difference = "min", "min", "min"

        info = ""
        for i in range(self.cluster_num):
            acc, client_loss, _ = model.test(client_weights, self.train_ds_list[i])
            _, cluster_loss, _ = model.test(cluster_weights[i], self.train_ds_list[i])
            loss_difference_rst.append(abs(client_loss-cluster_loss))
            loss_rst.append(client_loss)
            model_difference = abs(Tools.compute_weights_difference(client_weights, cluster_weights[i]))
            model_difference_rst.append(model_difference)
            print("cluster {0}, loss: {1:.4f}, client loss: {2:.4f}, loss difference: {3:.4f}, model difference{4:.4f}".format(i, cluster_loss, client_loss, abs(client_loss-cluster_loss), model_difference))
            info += "cluster {0}, loss: {1:.4f}, client loss: {2:.4f}, loss difference: {3:.4f}, model difference{4:.4f}\n".format(i, cluster_loss, client_loss, abs(client_loss-cluster_loss), model_difference)
            rst_acc.append(rst_acc)

        rst = []
        loss_rst_original = loss_rst[::]
        loss_difference_rst_original = loss_difference_rst[::]
        model_difference_rst_original = model_difference_rst[::]

        no_need_idx = []
        if cluster_num == 6 and data_category == "FashionMNIST":
            for i in range(self.cluster_num):
                if loss_rst[i] > 50:
                    no_need_idx.append(i)
        if cluster_num == 4 and data_category == "FashionMNIST":
            for i in range(self.cluster_num):
                if loss_rst[i] > 50:
                    no_need_idx.append(i)

        loss_rst_no_need, loss_difference_rst_no_need, model_difference_rst_no_need = [], [], []
        for i in range(self.cluster_num):
            if i not in no_need_idx:
                loss_rst_no_need.append(loss_rst[i])
                loss_difference_rst_no_need.append(loss_difference_rst[i])
                model_difference_rst_no_need.append(model_difference_rst[i])

        loss_rst = loss_rst_no_need[::]
        loss_difference_rst = loss_difference_rst_no_need[::]
        model_difference_rst = model_difference_rst_no_need[::]

        # fix on loss_rst, loss_difference, model_difference
        if len(loss_rst) == 0: loss_rst.append(min(loss_rst_original))
        min_1 = min(loss_rst) if bar_loss == "min" else bar_loss
        min_2 = min(loss_difference_rst) if bar_loss_difference == "min" else bar_loss_difference
        min_3 = min(model_difference_rst) if bar_model_difference == "min" else bar_model_difference

        for i in range(self.cluster_num-len(no_need_idx)):
            loss_rst[i] = loss_rst[i] - min_1
            loss_difference_rst[i] = loss_difference_rst[i] - min_2
            model_difference_rst[i] = model_difference_rst[i] - min_3

        if self.cluster_num-len(no_need_idx) >= 2:
            for i in range(self.cluster_num-len(no_need_idx)):
                a = (sum(loss_rst) - loss_rst[i]) / (sum(loss_rst) * (len(loss_difference_rst) - 1))
                b = (sum(loss_difference_rst) - loss_difference_rst[i]) / (
                            (len(loss_difference_rst) - 1) * sum(loss_difference_rst))
                c = (sum(model_difference_rst) - model_difference_rst[i]) / (
                            (len(model_difference_rst) - 1) * sum(model_difference_rst))
                rst.append(alpha1*a+alpha2*b+(1-alpha1-alpha2)*c)
        else:
            rst.append(1)

        for idx in no_need_idx:
            rst.insert(idx, 0)
        return rst, loss_rst_original, loss_difference_rst_original, model_difference_rst_original, info

if __name__ == "__main__":


    loss_rst = [96.0581, 90.4337, 87.4797, 89.9601]
    loss_difference_rst = [34.6635, 30.7015, 32.4990, 35.0418]
    min_1 = min(loss_rst)
    min_2 = min(loss_difference_rst)
    rst = []
    for i in range(4):
        loss_rst[i] = loss_rst[i]-min_1
        loss_difference_rst[i] = loss_difference_rst[i]-min_2
    for i in range(4):
        a = (sum(loss_rst) - loss_rst[i]) / (sum(loss_rst)*(len(loss_difference_rst)-1))
        print(a)
        b = (sum(loss_difference_rst) - loss_difference_rst[i]) / ((len(loss_difference_rst)-1) * sum(loss_difference_rst))
        rst.append(0.8 * a + 0.2 * b)
    print(sum(rst))
    print(rst)
    new_distance = Tools.softmax(rst, 10)
    print(new_distance)


