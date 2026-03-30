import src.utils.Tools as Tools
from src.fedasync import model
class DigitRecognitionClient:
    def __init__(self, client_config, idx, cluster_num, client_self_just=False):

        self.self_just_version = client_self_just
        self.normal = False
        self.percentage_list = []
        if self.self_just_version == False:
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

        self.c_time = None
        self.idx = idx
        self.main_cluster = self.idx % cluster_num
        self.cluster_num = cluster_num
        self.epoch = client_config["epochs"]
        self.mu = client_config["mu"]
        self.train_dataset_index = None
        self.test_dataset_index = None

    def get_main_cluster(self):
        return self.main_cluster

    def initialize(self, training_data_shards, testing_data_shards, timestamp, weights, model: model.Model, train_dataset_index=None, test_dataset_index=None):

        self.train_dataset_index = train_dataset_index
        self.test_dataset_index = test_dataset_index
        self.set_client_global_weight(weights)
        self.set_client_time(timestamp)
        if self.normal:
            dataset = Tools.construct_dataset_via_shards(training_data_shards)
            self.dataset = dataset
            local_weights, _ = model.train(epoch=self.epoch, mu=0, train_ds=self.dataset, weights=weights)  # Use global weights to initialize
            self.set_client_local_weight(local_weights)
            self.appd_weights = local_weights
            self.test_dataset = Tools.construct_dataset_via_shards(testing_data_shards)
        if self.self_just_version:
            dataset = Tools.construct_dataset_via_shards(training_data_shards)
            self.dataset = dataset
            self.percentage_list = self.no_just_get_each_cluster_percentage(model)
            local_weights, _ = model.train_self_just(epoch=self.epoch, mu=self.mu, train_ds=self.dataset, weights_list=self.percentage_list, global_model_list=self.global_weights)
            self.set_client_local_weight(local_weights)
            self.appd_weights = local_weights
            self.test_dataset = Tools.construct_dataset_via_shards(testing_data_shards)

        return self.local_weights, timestamp

    def set_client_global_weight(self, weights):
        self.global_weights = weights

    def set_client_time(self, timestamp):
        self.c_time = timestamp

    def get_client_time(self):
        return self.c_time

    def set_client_local_weight(self, weights):
        self.local_weights = weights
    def get_client_local_weight(self):
        return self.local_weights

    def no_just_get_each_cluster_percentage(self, model):
        return model.compute_ratio_percentage(self.global_weights, self.dataset)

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

    def shallow_update(self, weights, timestamp):
        if self.normal:
            self.set_client_local_weight(weights)
            self.set_client_global_weight(weights)
            self.set_client_time(timestamp)
        if self.self_just_version:
            self.set_client_local_weight(Tools.compute_weights(weights, self.percentage_list))
            self.set_client_global_weight(weights)
            self.set_client_time(timestamp)

    def one_run(self, training_data_shards, testing_data_shards, local_model: model.Model, global_model: model.Model, train_dataset_index=None, test_dataset_index=None):
        self.train_dataset_index = train_dataset_index
        self.test_dataset_index = test_dataset_index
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
            local_weights, _ = local_model.train_self_just(epoch=self.epoch, mu=self.mu, train_ds=self.dataset,
                                                           weights_list=self.percentage_list,
                                                           global_model_list=self.global_weights)
            self.appd_weights = local_weights

            self.set_client_local_weight(local_weights)
            self.test_dataset = Tools.construct_dataset_via_shards(testing_data_shards)
        if self.normal:
            global_model.load_weights(self.global_weights)
            dataset = Tools.construct_dataset_via_shards(training_data_shards)
            self.dataset = dataset

            local_weights, _ = local_model.train(epoch=self.epoch, mu=self.mu, train_ds=self.dataset,
                                                 weights=self.global_weights, global_model=global_model)
            self.appd_weights = local_weights
            self.set_client_local_weight(local_weights)
            self.test_dataset = Tools.construct_dataset_via_shards(testing_data_shards)


    def test(self, model: model.Model):
        accuracy, _, _ = model.test(self.get_client_local_weight(), self.test_dataset)
        return accuracy
