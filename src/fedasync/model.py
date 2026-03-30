import torch
from src.model import CNN, resnet, util
from src.utils import ModuleFindTool
import torch.optim as optim
from torch.utils.data import DataLoader
import src.utils.Tools as Tools

class Model():
    def __init__(self, config, label_num=100):
        self.dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model = None
        self.opti = None
        self.optimizer_config = config["optimizer"]

        if config["model_file"] == "CNN":
            self.type = "CNN"
            self.model = CNN.CNN()
            opti_class = ModuleFindTool.find_opti_by_string(self.optimizer_config["name"])
            self.opti = opti_class(self.model.parameters(), lr=self.optimizer_config["lr"],
                                   weight_decay=self.optimizer_config["weight_decay"])
        elif config["model_file"] == "CNN2":
            self.type = "CNN2"
            self.model = CNN.CNN2()
            opti_class = ModuleFindTool.find_opti_by_string(self.optimizer_config["name"])
            self.opti = opti_class(self.model.parameters(), lr=self.optimizer_config["lr"],
                                   weight_decay=self.optimizer_config["weight_decay"])
        elif config["model_file"] == "ResNet":
            self.type = "ResNet"
            self.model = resnet.resnet18(label_num)
            self.opti = optim.SGD(
                self.model.parameters(), lr=self.optimizer_config["lr"], momentum=self.optimizer_config["momentum"],
                weight_decay=self.optimizer_config["weight_decay"])

        self.model = self.model.to(self.dev)

        # loss函数

        self.loss_func = ModuleFindTool.find_F_by_string(config["loss"])

        self.batch_size = config["batch_size"]

    def train(self, epoch, mu, train_ds, training_acc_bar=1, accuracy_times_bar=5, weights=None, global_model=None):
        train_dl = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True)
        if weights != None:
            self.model.load_state_dict(weights)
        # else:
        #     self.model.load_state_dict(self.new_weights(self.model.state_dict()))
        _, local_weights, m = util.train_one_epoch(epoch, self.dev, train_dl, self.loss_func, self.opti,
                                                mu, self.batch_size, self.model, global_model, training_acc_bar, accuracy_times_bar)
        del train_dl
        return local_weights, m

    def test(self, weights, test_ds):
        test_dl = DataLoader(test_ds, batch_size=self.batch_size, shuffle=False)
        self.model.load_state_dict(weights)
        accuracy, loss, output = util.test_all(self.model, self.loss_func, test_dl)
        del test_dl
        return accuracy, loss, output

    def load_weights(self, weights):
        self.model.load_state_dict(weights)

    def get_parameters(self):
        return self.model.parameters()

    def teacher_and_student_training(self, client_weights, cluster_weights, train_ds, epoch, temperature, alpha, start="cluster"):
        train_dl = DataLoader(train_ds, batch_size=self.batch_size, shuffle=False)
        self.model.load_state_dict(client_weights)
        outputs = util.get_teacher_outputs(self.model, train_dl)
        if start == "random":
            if self.type == "CNN":
                self.model = CNN.CNN()
                self.model = self.model.to(self.dev)
            elif self.type == "ResNet":
                self.model = resnet.resnet18()
                self.model = self.model.to(self.dev)
            else:
                print("Error")
        elif start == "cluster":
            self.model.load_state_dict(cluster_weights)
        else:
            print("Error")
        weights, info = util.train_student(epoch, self.model, self.dev, train_dl, self.opti, self.loss_func, temperature, alpha, outputs)
        del train_dl
        return weights, info

    def new_weights(self, weights):
        new_weights = {}
        for key, var in weights.items():
            new_weights[key] = var.clone()
            if torch.cuda.is_available():
                new_weights[key] = new_weights[key].cuda()
                new_weights[key] = 0 * new_weights[key]
        return new_weights

    def train_self_just(self, epoch, mu, train_ds, weights_list, global_model_list, training_acc_bar=1, accuracy_times_bar=5):
        train_dl = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True)
        # weights_list should be a list.
        # weights_initial should be the initialized weight.
        weights_initial = Tools.compute_weights(global_model_list, weights_list)
        self.model.load_state_dict(weights_initial)
        # else:
        #     self.model.load_state_dict(self.new_weights(self.model.state_dict()))
        _, local_weights, m = util.train_one_epoch_self_just(epoch, self.dev, train_dl, self.loss_func, self.opti,
                                                mu, self.batch_size, self.model, global_model_list, training_acc_bar, accuracy_times_bar, weights_list)
        del train_dl
        return local_weights, m

    def compute_ratio_percentage(self, weights_list, dataset):
        test_dl = DataLoader(dataset, batch_size=1, shuffle=False)
        loss_list = []
        for weights in weights_list:
            self.model.load_state_dict(weights)
            loss_list.append(util.test_percentage(self.model, self.loss_func, test_dl))
        del test_dl

        weights_count = [0 for i in range(len(weights_list))]
        for j in range(len(loss_list[0])):
            this_row = []
            for i in range(0, len(loss_list)):
                this_row.append(loss_list[i][j])
            weights_count[this_row.index(min(this_row))] += 1

        print(weights_count)
        percentage = [weights_count[i]/sum(weights_count) for i in range(len(weights_count))]

        print(percentage)

        return percentage
