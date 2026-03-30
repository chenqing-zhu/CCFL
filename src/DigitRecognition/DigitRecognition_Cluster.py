import src.fedasync.model as model
class DigitRecognitionCluster():

    def __init__(self, cluster_config, name, index, timestamp, pretrain_dataset, validation_dataset, test_dataset):
        self.name = name
        self.pretrain_dataset = pretrain_dataset
        self.validation_dataset = validation_dataset
        self.test_dataset = test_dataset
        self.index = index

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
        self.timestamp = timestamp
        self.weights = None

        self.epoch = cluster_config["epochs"]
        if isinstance(self.epoch, list):
            self.epoch = self.epoch[index]
        self.mu = cluster_config["mu"]

    def pre_training(self, model: model.Model):
        weights, _ = model.train(epoch=self.epoch, mu=self.mu, train_ds=self.pretrain_dataset,
                                 training_acc_bar=self.training_acc_bar, accuracy_times_bar=self.accuracy_times_bar)
        self.add_weights(weights)
        return weights

    def training(self, timestamp, weights):
        self.add_time_and_weights(timestamp, weights)

    def test_model_accuracy(self, model: model.Model):
        accuracy, _, _ = model.test(self.weights, self.test_dataset)
        return accuracy

    def add_weights(self, new_weights):
        self.weights = new_weights

    def get_latest_weights(self):
        return self.weights

    def add_time(self, new_time):
        self.timestamp = new_time

    def get_latest_time(self):
        return self.timestamp


    def add_time_and_weights(self, new_time, new_weights):
        self.add_time(new_time)
        self.add_weights(new_weights)