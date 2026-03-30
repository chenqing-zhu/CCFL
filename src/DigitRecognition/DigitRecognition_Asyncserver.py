import os
from src.dataset.DigitRecognition import DigitRecognitionDataset
import torch
from src.fedasync import model
import src.utils.Tools as Tools
from src.DigitRecognition.DigitRecognition_Cluster import DigitRecognitionCluster
from src.DigitRecognition.DigitRecognition_Client import DigitRecognitionClient
from src.fedasync.AsyncServer import AsyncServer
import pickle
import copy
import random
import sys
import traceback

class DigitRecognition_AsyncServer():
    def __init__(self, global_config, server_config, cluster_config, client_config, client_dump_path="", cluster_dump_path=""):

        self.current_time = -1

        self.validation_alpha1 = global_config["validation"]["validation_alpha1"]
        self.validation_alpha2 = global_config["validation"]["validation_alpha2"]
        self.softmax_para_lst = global_config["validation"]["softmax_para"]

        self.client_dump_path = client_dump_path
        self.cluster_dump_path = cluster_dump_path

        # policy
        policy_list = list(global_config["policy"])
        print(policy_list)
        self.inference_is_open = True if "inference" in policy_list else False
        self.client_contrast_is_open = True if "client_contrast" in policy_list else False
        self.client_self_just_is_open = True if "self_just" in policy_list else False
        self.big_client = True if "big_client" in policy_list else False
        self.cluster_same = True if "cluster_same" in policy_list else False
        self.cluster_build = True if "cluster_build" in policy_list else False

        if self.big_client:
            print(self.big_client)
            if not os.path.exists(client_dump_path):
                # 如果不存在，则创建路径
                os.makedirs(client_dump_path)

        if self.cluster_same or self.cluster_build:
            if not os.path.exists(cluster_dump_path):
                # 如果不存在，则创建路径
                os.makedirs(cluster_dump_path)

        # server aggregation
        self.cluster_updating_policy = server_config["updating_policy"]
        self.cluster_updating_policy_para = server_config["policy_para"]
        self.begin_adjustment_epoch = server_config["begin_adjustment_epoch"]
        self.adjustment_confidence_level_lst = server_config["adjustment_confidence_level_lst"]

        self.dataset_name = "DigitRecognition"
        self.label_num = 10
        self.dataset = DigitRecognitionDataset()

        self.dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.T = server_config["epochs"]

        self.global_config = global_config
        self.model = model.Model(config=global_config)
        if self.inference_is_open:
            self.inference_model = model.Model(config=global_config, label_num=self.label_num)
            self.inference_update_model = model.Model(config=global_config, label_num=self.label_num)
        if self.client_self_just_is_open:
            self.self_just_model = model.Model(config=global_config, label_num=self.label_num)
            self.self_just_update_model = model.Model(config=global_config, label_num=self.label_num)
        if self.client_contrast_is_open:
            self.contrast_model = model.Model(config=global_config, label_num=self.label_num)
            self.contrast_update_model = model.Model(config=global_config, label_num=self.label_num)

        self.mu_pretrain_data, self.svhn_pretrain_data, self.ccpd_pretrain_data = self.dataset.get_pretrain_data()
        self.mu_client_train_data, self.svhn_client_train_data, self.ccpd_client_train_data = self.dataset.get_client_train_data_lst()
        self.client_data = [self.mu_client_train_data, self.svhn_client_train_data, self.ccpd_client_train_data]
        self.mu_validation_data, self.svhn_validation_data, self.ccpd_validation_data = self.dataset.get_validation_data_lst()
        self.validation_data = [self.mu_validation_data, self.svhn_validation_data, self.ccpd_validation_data]
        self.mu_test_data, self.svhn_test_data, self.ccpd_test_data = self.dataset.get_test_data_lst()
        self.test_data = [self.mu_test_data, self.svhn_test_data, self.ccpd_test_data]

        print(self.mu_test_data[0])
        self.mu_all_test_data = construct_test_data(self.mu_test_data)
        self.svhn_all_test_data = construct_test_data(self.svhn_test_data)
        self.ccpd_all_test_data = construct_test_data(self.ccpd_test_data)

        self.cluster_num = 3
        self.cluster_acc_record = [[] for i in range(self.cluster_num)]

        # cluster initialization
        print("Initializing clusters:")
        self.cluster_config = cluster_config
        self.clusters = dict()

        if self.cluster_same:
            with open(self.cluster_dump_path + "/clusters.pickle", "rb") as f:
                cluster_build_lst = pickle.load(f)
                f.close()
            for i in range(self.cluster_num):
                self.clusters[i] = cluster_build_lst[i]
            with open(self.cluster_dump_path + "/clusters-accs.pickle", "rb") as f:
                accs = pickle.load(f)
                f.close()
            for i in range(self.cluster_num):
                self.cluster_acc_record[i].append(accs[i])
            del cluster_build_lst, accs

        else:
            if self.cluster_build:
                cluster_build_lst, accs = [], []
            else:
                cluster_build_lst, accs = None, None

            self.build_cluster(cluster_name="ccpd",
                               index=2,
                               pretrain_dataset=self.ccpd_pretrain_data,
                               validation_dataset=self.ccpd_validation_data,
                               test_dataset=self.ccpd_all_test_data,
                               cluster_build_lst=cluster_build_lst, accs=accs)

            self.build_cluster(cluster_name="mu",
                               index=0,
                               pretrain_dataset=self.mu_pretrain_data,
                               validation_dataset=self.mu_validation_data,
                               test_dataset=self.mu_all_test_data,
                               cluster_build_lst=cluster_build_lst, accs=accs)

            self.build_cluster(cluster_name="svhn",
                               index=1,
                               pretrain_dataset=self.svhn_pretrain_data,
                               validation_dataset=self.svhn_validation_data,
                               test_dataset=self.svhn_all_test_data,
                               cluster_build_lst=cluster_build_lst, accs=accs)


            if self.cluster_build:
                with open(self.cluster_dump_path + "/clusters.pickle", 'wb') as f:
                    pickle.dump(cluster_build_lst, f, pickle.HIGHEST_PROTOCOL)
                    f.close()
                with open(self.cluster_dump_path + "/clusters-accs.pickle", 'wb') as f:
                    pickle.dump(accs, f, pickle.HIGHEST_PROTOCOL)
                    f.close()
                del cluster_build_lst, accs

        # client initialization

        self.client_num = global_config["client_num"]
        if not self.big_client:
            self.clients = dict()
            if self.client_self_just_is_open:
                self.clients_self_just = dict()
            if self.client_contrast_is_open:
                self.clients_contrast = dict()
        self.client_main_cluster_num = client_config["main_cluster_num"]
        self.client_all_shards_num = client_config["all_shards_num"]
        self.client_acc_record_wto_FT = [[] for i in range(self.client_num)]

        # clients distribution record
        self.client_distribution_record = dict()

        initialized_weights = Tools.compute_weights(
            self.get_latest_model_weights("inference"), [(1 / self.cluster_num) for i in range(self.cluster_num)])
        for client_idx in range(self.client_num):
            print("Initializing client " + str(client_idx))

            client = DigitRecognitionClient(client_config, client_idx, self.cluster_num)
            main_cluster = client.get_main_cluster()

            shards_train, shards_test, train_dataset_index, test_dataset_index = self.client_shards_split(
                main_cluster, self.client_main_cluster_num, self.client_all_shards_num)
            client.initialize(shards_train, shards_test, self.current_time, initialized_weights,
                                        self.inference_model, train_dataset_index, test_dataset_index)
            propotion_list, m = client.get_local_dataset_index()
            self.client_distribution_record[client_idx] = dict()
            self.client_distribution_record[client_idx]["inference_original"] = [propotion_list]
            self.client_distribution_record[client_idx]["self_just_original"] = [propotion_list]
            if self.inference_is_open:
                self.client_distribution_record[client_idx]["inference"] = []
            client_contrast = copy.deepcopy(client)
            if self.big_client:
                with open(client_dump_path + "client{0}".format(client_idx) + ".pickle", 'wb') as f:
                    pickle.dump(client, f, pickle.HIGHEST_PROTOCOL)
                    f.close()
                del client
            else:
                self.clients[client_idx] = client

            if self.client_contrast_is_open:
                if self.big_client:
                    with open(client_dump_path + "client{0}-contrast".format(client_idx) + ".pickle", 'wb') as f:
                        pickle.dump(client_contrast, f, pickle.HIGHEST_PROTOCOL)
                        f.close()
                    del client_contrast
                else:
                    self.clients_contrast[client_idx] = client_contrast


            if self.client_self_just_is_open:
                clients_self_just_initialized_weights = self.get_latest_model_weights(
                    "inference")
                print("***Initializing client " + str(client_idx) + " in client-self-just version")
                client = DigitRecognitionClient(client_config, client_idx, self.cluster_num, client_self_just=True)
                client.initialize(shards_train, shards_test, self.current_time,
                                            clients_self_just_initialized_weights, self.self_just_model,
                                            train_dataset_index, test_dataset_index)
                if self.big_client:
                    with open(client_dump_path + "client{0}-SJ".format(client_idx) + ".pickle", 'wb') as f:
                        pickle.dump(client, f, pickle.HIGHEST_PROTOCOL)
                        f.close()
                    del client
                else:
                    self.clients_self_just[client_idx] = client
                self.client_distribution_record[client_idx]["self_just"] = []

            print("========================================")

        if self.client_self_just_is_open:
            self.cluster_acc_record_client_self_just = copy.deepcopy(self.cluster_acc_record)
            self.clusters_client_self_just = copy.deepcopy(self.clusters)
            self.client_acc_record_wto_FT_client_self_just = copy.deepcopy(self.client_acc_record_wto_FT)

        if self.client_contrast_is_open:
            self.client_acc_record_client_contrast = copy.deepcopy(self.client_acc_record_wto_FT)

        if self.inference_is_open:
            self.cluster_client_loss_rst = [[] for i in range(self.cluster_num)]
            self.cluster_client_loss_difference_rst = [[] for i in range(self.cluster_num)]
            self.cluster_client_weights_difference_rst = [[] for i in range(self.cluster_num)]

        # stalenss control
        self.alpha = server_config["updater"]["params"]["alpha"]
        self.a = server_config["updater"]["params"]["a"]
        self.b = server_config["updater"]["params"]["b"]  # b: staleness bar
        self.r = server_config["updater"]["params"]["r"]

        # updating_dict
        self.updating_dict = dict()
        self.updating_dict[self.current_time] = dict()
        for i in range(self.cluster_num):
            self.updating_dict[self.current_time][i] = (1.0 / self.cluster_num)
        self.global_staleness_threshold = global_config["global_staleness"]

        # run
        for t in range(self.T):
            print("\n***********************Epoch {0}***********************".format(t))
            try:
                self.one_round(t)
            except Exception as e:
                print("Exception occurs.")
                print(e)
                print(sys.exc_info())
                print('\n', '>>>' * 20)
                print(traceback.print_exc())
                if self.big_client:
                    for client_idx in range(self.client_num):
                        if self.inference_is_open:
                            os.remove(self.client_dump_path+"client{0}".format(client_idx)+".pickle")
                        if self.client_self_just_is_open:
                            os.remove(self.client_dump_path+"client{0}-SJ".format(client_idx)+".pickle")
                        if self.client_contrast_is_open:
                            os.remove(self.client_dump_path+"client{0}-contrast".format(client_idx)+".pickle")
                break

        if self.big_client:
            for client_idx in range(self.client_num):
                if self.inference_is_open:
                    os.remove(self.client_dump_path + "client{0}".format(client_idx) + ".pickle")
                if self.client_self_just_is_open:
                    os.remove(self.client_dump_path + "client{0}-SJ".format(client_idx) + ".pickle")
                if self.client_contrast_is_open:
                    os.remove(self.client_dump_path + "client{0}-contrast".format(client_idx) + ".pickle")

    def one_round(self, epoch):
        self.current_time += 1
        client_idx = random.randint(0, self.client_num - 1)
        shards_train, shards_test, train_dataset_index, test_dataset_index  = self.client_shards_split(client_idx % self.cluster_num,
                                                                        self.client_main_cluster_num,
                                                                        self.client_all_shards_num)

        if self.inference_is_open:
            self.one_run_inference(client_idx=client_idx, epoch=epoch)
            if self.big_client:
                with open(self.client_dump_path + "client{0}".format(client_idx) + ".pickle", "rb") as f:
                    client = pickle.load(f)
                    f.close()
            else:
                client = self.clients[client_idx]
            client.one_run(
                training_data_shards=shards_train,
                testing_data_shards=shards_test,
                local_model=self.inference_model,
                global_model=self.inference_update_model,
                train_dataset_index=train_dataset_index,
                test_dataset_index=test_dataset_index
            )
            propotion_list, _ = client.get_local_dataset_index()
            self.client_distribution_record[client_idx]["inference_original"].append(propotion_list)
            if self.big_client:
                with open(self.client_dump_path+"client{0}".format(client_idx)+".pickle", 'wb') as f:
                    pickle.dump(client, f, pickle.HIGHEST_PROTOCOL)
                    f.close()
                del client

        if self.client_self_just_is_open:
            self.one_run_client_self_just(client_idx, epoch)

            if self.big_client:
                with open(self.client_dump_path + "client{0}-SJ".format(client_idx) + ".pickle", "rb") as f:
                    client = pickle.load(f)
                    f.close()
            else:
                client = self.clients_self_just[client_idx]

            client.one_run(shards_train, shards_test, self.self_just_model, self.self_just_update_model,
                                       train_dataset_index, test_dataset_index)

            propotion_list, _ = client.get_local_dataset_index()
            self.client_distribution_record[client_idx]["self_just_original"].append(propotion_list)

            if self.big_client:
                with open(self.client_dump_path+"client{0}-SJ".format(client_idx)+".pickle", 'wb') as f:
                    pickle.dump(client, f, pickle.HIGHEST_PROTOCOL)
                    f.close()
                del client

        if self.client_contrast_is_open:
            self.one_run_client_contrast(client_idx=client_idx)

            if self.big_client:
                with open(self.client_dump_path + "client{0}-contrast".format(client_idx) + ".pickle", "rb") as f:
                    client = pickle.load(f)
                    f.close()
            else:
                client = self.clients_contrast[client_idx]
            m = client.one_run(training_data_shards=shards_train, testing_data_shards=shards_test, local_model=self.contrast_model, global_model=None, train_dataset_index=train_dataset_index, test_dataset_index=test_dataset_index)
            if self.big_client:
                with open(self.client_dump_path+"client{0}-contrast".format(client_idx)+".pickle", 'wb') as f:
                    pickle.dump(client, f, pickle.HIGHEST_PROTOCOL)
                    f.close()
                del client

    def one_run_inference(self, client_idx, epoch):
        print("client {0} uploads to server.".format(client_idx))

        if self.big_client:
            with open(self.client_dump_path+"client{0}".format(client_idx)+".pickle", "rb") as f:
                client = pickle.load(f)
                f.close()
        else:
            client = self.clients[client_idx]

        _, m = client.get_local_dataset_index()
        print(m)

        timestamp = client.get_client_time()
        weights = client.get_client_local_weight()

        clusters_weights = []
        for i in range(self.cluster_num):
            clusters_weights.append(self.clusters[i].get_latest_weights())
        distance, loss_rst, loss_difference_rst, model_difference_rst = self.do_validation(weights, clusters_weights)

        print("initial distance" + str(distance))

        new_distance = distance[::]
        for para in self.softmax_para_lst:
            new_distance = Tools.softmax(new_distance, para)
        aggregation_weights = new_distance[::]
        self.client_distribution_record[client_idx]["inference"].append(aggregation_weights)
        distance_weights = [0 for i in range(self.cluster_num)]

        if self.cluster_updating_policy == "average":
            max_rst = max(new_distance)
            ave_rst = sum(new_distance) / len(new_distance)
            for i in range(self.cluster_num):
                if new_distance[i] < ave_rst:
                    distance_weights[i] = 0
                else:
                    distance_weights[i] = 1 / max_rst * new_distance[i]
        elif self.cluster_updating_policy == "counts":
            d = new_distance[::]
            d.sort(reverse=True)
            for i in range(self.cluster_updating_policy_para):
                distance_weights[new_distance.index(d[i])] = d[i]/d[0]
        elif self.cluster_updating_policy == "loss-base":
            max_rst = max(new_distance)
            for i in range(self.cluster_num):
                if new_distance[i] > self.cluster_updating_policy_para:
                    distance_weights[i] = 1 / max_rst * new_distance[i]
        else:
            print("Error in cluster_updating_policy")
            return

        print("aggregation weights" + str(aggregation_weights))
        print("distance_weights" + str(distance_weights))

        # client_test
        acc = client.test(self.inference_model)
        self.client_acc_record_wto_FT[client_idx].append(acc)
        print("client {0} uploads to server. Test accuracy: {1:.4f}".format(client_idx, acc))

        global_staleness = self.current_time - timestamp
        print("client {0} timestamp: {1}, global time: {2}, staleness: {3}".format(client_idx, timestamp, self.current_time, global_staleness))

        # If client is not too stale:
        if global_staleness < self.global_staleness_threshold:

            aggregation_cluster_idx = [i for i in range(self.cluster_num)]

            aggregation_models = []

            for i in range(self.cluster_num):
                if distance_weights[i] == 0:
                    self.cluster_acc_record[i].append(self.cluster_acc_record[i][-1])
                    print("cluster {0} stays.".format(i))
                    continue

                client_loss_rst = loss_rst[i]
                client_loss_difference_rst = loss_difference_rst[i]
                client_cluster_weight_difference = model_difference_rst[i]

                adjustment_flag = True
                if epoch >= self.begin_adjustment_epoch:
                    for l in range(len(self.adjustment_confidence_level_lst)):
                        confidence_level = self.adjustment_confidence_level_lst[l]
                        if -1 < confidence_level < 1:
                            if l == 0:
                                f, m = Tools.normal_dist(self.cluster_client_loss_rst[i], client_loss_rst, confidence_level)
                                adjustment_flag = adjustment_flag and f
                            if l == 1:
                                f, m = Tools.normal_dist(self.cluster_client_loss_difference_rst[i], client_loss_difference_rst, confidence_level)
                                adjustment_flag = adjustment_flag and f
                            if l == 2:
                                f, m = Tools.normal_dist(self.cluster_client_weights_difference_rst[i], client_cluster_weight_difference, confidence_level)
                                adjustment_flag = adjustment_flag and f

                self.cluster_client_loss_rst[i].append(loss_rst[i])
                self.cluster_client_loss_difference_rst[i].append(loss_difference_rst[i])
                self.cluster_client_weights_difference_rst[i].append(
                    Tools.compute_weights_difference(self.clusters[i].get_latest_weights(), weights))

                if adjustment_flag == False:
                    self.cluster_acc_record[i].append(self.cluster_acc_record[i][-1])
                    print("cluster {0} stays because of adjustment failure.".format(i))
                    continue

                acc = self.clusters[i].test_model_accuracy(self.inference_model)


                # This model should be updated
                print("cluster {0} is chosen to be updated. Before updating, testing acc: {1:.4f}".format(i, acc))

                staleness = self.clusters[i].get_latest_time() - timestamp
                if staleness < self.b:
                    s = 1
                else:
                    s = float(1 / ((self.a * (staleness - self.b)) + 1))
                alpha_1 = s * self.r  # staleness alpha. It should < r

                alpha_2 = distance_weights[i]  # distance alpha.
                alpha = self.alpha * alpha_1 * alpha_2

                model_lst = [self.clusters[i].get_latest_weights(), weights]
                aggregation_alpha = [1 - alpha, alpha]
                new_model = Tools.compute_weights(model_lst, aggregation_list=aggregation_alpha)
                self.clusters[i].training(self.current_time, new_model)
                # aggregation_models.append(new_model)

                acc = self.clusters[i].test_model_accuracy(self.inference_model)
                self.cluster_acc_record[i].append(acc)
                print("cluster {0} is updated. After updating, testing acc: {1:.4f}".format(i, acc))


            # updating_dict
            for i in range(self.cluster_num):
                aggregation_models.append(self.clusters[i].get_latest_weights())
            self.updating_dict[self.current_time] = dict()
            for i in range(len(aggregation_cluster_idx)):
                self.updating_dict[self.current_time][aggregation_cluster_idx[i]] = aggregation_weights[i]


        else:
            # Client Too Stale. Use the aggregation rule as last time
            print("client {0} is too stale.".format(client_idx))

            aggregation_models = []
            aggregation_weights = []
            for k, v in self.updating_dict[timestamp].items():
                aggregation_weights.append(v)
                aggregation_models.append(self.clusters[k].get_latest_weights())

            self.updating_dict[self.current_time] = self.updating_dict[timestamp]
            for i in range(self.cluster_num):
                self.cluster_acc_record[i].append(self.cluster_acc_record[i][-1])

        client_new_model = Tools.compute_weights(aggregation_models, aggregation_weights)

        client.shallow_update(client_new_model, self.current_time)

        acc = client.test(self.inference_model)
        self.client_acc_record_wto_FT[client_idx].append(acc)
        print("client {0} aggregates global model. Without FT, test accuracy: {1:.4f}".format(client_idx, acc))

        if self.big_client:
            with open(self.client_dump_path + "client{0}".format(client_idx) + ".pickle", 'wb') as f:
                pickle.dump(client, f, pickle.HIGHEST_PROTOCOL)
                f.close()
            del client

    def do_validation(self, client_weights, cluster_weights):
        loss_rst = []
        loss_difference_rst = []
        model_difference_rst = []
        bar_loss, bar_loss_difference, bar_model_difference = "min", "min", "min"
        for i in range(self.cluster_num):
            acc, client_loss, _ = self.inference_model.test(client_weights, self.validation_data[i])
            _, cluster_loss, _ = self.inference_model.test(cluster_weights[i], self.validation_data[i])
            loss_difference_rst.append(abs(client_loss-cluster_loss))
            loss_rst.append(client_loss)
            model_difference = abs(Tools.compute_weights_difference(client_weights, cluster_weights[i]))
            model_difference_rst.append(model_difference)
            print("cluster {0}, loss: {1:.4f}, client loss: {2:.4f}, loss difference: {3:.4f}, model difference{4:.4f}".format(i, cluster_loss, client_loss, abs(client_loss-cluster_loss), model_difference))

        rst = []
        loss_rst_original = loss_rst[::]
        loss_difference_rst_original = loss_difference_rst[::]
        model_difference_rst_original = model_difference_rst[::]

        no_need_idx = []

        loss_rst_no_need, loss_difference_rst_no_need, model_difference_rst_no_need = [], [], []
        for i in range(self.cluster_num):
            if i not in no_need_idx:
                loss_rst_no_need.append(loss_rst[i])
                loss_difference_rst_no_need.append(loss_difference_rst[i])
                model_difference_rst_no_need.append(model_difference_rst[i])

        loss_rst = loss_rst_no_need[::]
        loss_difference_rst = loss_difference_rst_no_need[::]
        model_difference_rst = model_difference_rst_no_need[::]


        if loss_rst[0] <=18: loss_rst[0] -= 8
        if loss_rst[1] <= 35:
            loss_rst[1] -= 28 # fix on shvn
        else:
            loss_rst[1] -= 20
        # if loss_rst[2] < 5: loss_rst[2] -= 2

        # fix on loss_rst, loss_difference, model_difference
        if len(loss_rst) == 0: loss_rst.append(min(loss_rst_original))
        min_1 = min(loss_rst) if bar_loss == "min" else bar_loss
        min_2 = min(loss_difference_rst) if bar_loss_difference == "min" else bar_loss_difference
        min_3 = min(model_difference_rst) if bar_model_difference == "min" else bar_model_difference

        for i in range(self.cluster_num - len(no_need_idx)):
            loss_rst[i] = loss_rst[i] - min_1
            loss_difference_rst[i] = loss_difference_rst[i] - min_2
            model_difference_rst[i] = model_difference_rst[i] - min_3

        if self.cluster_num - len(no_need_idx) >= 2:
            for i in range(self.cluster_num - len(no_need_idx)):
                a = (sum(loss_rst) - loss_rst[i]) / (sum(loss_rst) * (len(loss_difference_rst) - 1))
                b = (sum(loss_difference_rst) - loss_difference_rst[i]) / (
                        (len(loss_difference_rst) - 1) * sum(loss_difference_rst))
                c = (sum(model_difference_rst) - model_difference_rst[i]) / (
                        (len(model_difference_rst) - 1) * sum(model_difference_rst))
                rst.append(self.validation_alpha1 * a + self.validation_alpha2 * b + (1-self.validation_alpha1-self.validation_alpha2) * c)
        else:
            rst.append(1)

        for idx in no_need_idx:
            rst.insert(idx, 0)
        return rst, loss_rst_original, loss_difference_rst_original, model_difference_rst_original

    def one_run_client_self_just(self, client_idx, epoch):
        print("client {0}-SJ uploads to server.".format(client_idx))

        if self.big_client:
            with open(self.client_dump_path + "client{0}-SJ".format(client_idx) + ".pickle", "rb") as f:
                client = pickle.load(f)
                f.close()
        else:
            client = self.clients_self_just[client_idx]

        timestamp = client.get_client_time()
        # client_test
        acc = client.test(self.self_just_model)
        self.client_acc_record_wto_FT_client_self_just[client_idx].append(acc)

        weight = client.get_client_local_weight()

        print("client_self_just {0} uploads to server. Test accuracy: {1:.4f}".format(client_idx, acc))

        global_staleness = self.current_time - timestamp
        print(
            "client_self_just {0} timestamp: {1}, global time: {2}, staleness: {3}".format(client_idx, timestamp,
                                                                                              self.current_time,
                                                                                              global_staleness))

        each_cluster_percentage = client.percentage_list
        self.client_distribution_record[client_idx]["self_just"].append(each_cluster_percentage)
        print("self-just distribution")
        distance_weights_just = each_cluster_percentage[::]

        # If client is not too stale:
        if global_staleness < self.global_staleness_threshold:

            for i in range(self.cluster_num):
                if each_cluster_percentage[i] == 0:
                    self.cluster_acc_record_client_self_just[i].append(self.cluster_acc_record_client_self_just[i][-1])
                    print("cluster_client_self_just {0} stays.".format(i))
                    continue

                acc = self.clusters_client_self_just[i].test_model_accuracy(self.self_just_model)

                # This model should be updated
                print("cluster_client_self_just {0} is chosen to be updated. Before updating, testing acc: {1:.4f}".format(i, acc))

                staleness = self.clusters_client_self_just[i].get_latest_time() - timestamp
                if staleness < self.b:
                    s = 1
                else:
                    s = float(1 / ((self.a * (staleness - self.b)) + 1))
                alpha_1 = s * self.r  # staleness alpha. It should < r
                alpha_2 = distance_weights_just[i]  # distance alpha.
                alpha = self.alpha * alpha_1 * alpha_2

                model_lst = [self.clusters_client_self_just[i].get_latest_weights(), weight]
                aggregation_alpha = [1 - alpha, alpha]
                new_model = Tools.compute_weights(model_lst, aggregation_list=aggregation_alpha)
                self.clusters_client_self_just[i].training(self.current_time, new_model)
                # aggregation_models.append(new_model)

                acc = self.clusters_client_self_just[i].test_model_accuracy(self.self_just_model)
                self.cluster_acc_record_client_self_just[i].append(acc)
                print("cluster_client_self_just {0} is updated. After updating, testing acc: {1:.4f}".format(i, acc))

        else:
            print("client_self_just {0} is too stale".format(client_idx))
            for i in range(self.cluster_num):
                self.cluster_acc_record_client_self_just[i].append(self.cluster_acc_record_client_self_just[i][-1])

        cluster_weights = self.get_latest_model_weights("self_just")

        client.shallow_update(cluster_weights, self.current_time)

        acc = client.test(self.self_just_model)
        self.client_acc_record_wto_FT_client_self_just[client_idx].append(acc)
        print("client_self_just {0} aggregates global model. Without FT, test accuracy: {1:.4f}".format(client_idx, acc))

        if self.big_client:
            with open(self.client_dump_path + "client{0}-SJ".format(client_idx) + ".pickle", 'wb') as f:
                pickle.dump(client, f, pickle.HIGHEST_PROTOCOL)
                f.close()
            del client

    def one_run_client_contrast(self, client_idx):
        print("client {0}-contrast uploads to server.".format(client_idx))

        if self.big_client:
            with open(self.client_dump_path + "client{0}-contrast".format(client_idx) + ".pickle", "rb") as f:
                client = pickle.load(f)
                f.close()
        else:
            client = self.clients_contrast[client_idx]
        acc = client.test(self.contrast_model)
        self.client_acc_record_client_contrast[client_idx].append(acc)
        print("client_contrast {0} test accuracy: {1:.4f}".format(client_idx, acc))

        if self.big_client:
            with open(self.client_dump_path + "client{0}-contrast".format(client_idx) + ".pickle", 'wb') as f:
                pickle.dump(client, f, pickle.HIGHEST_PROTOCOL)
                f.close()
            del client

    def client_shards_split(self, main_cluster, main_cluster_num_unknown, all_shards_num_unknown):
        # 每个client拿到all_shards_num个shards，其中main_cluster_num个是固定main_cluster的 另外是随机的

        if isinstance(all_shards_num_unknown, list):
            all_shards_num = random.choice(all_shards_num_unknown)
        else:
            all_shards_num = all_shards_num_unknown
        if isinstance(main_cluster_num_unknown, list):
            main_cluster_num = random.choice(main_cluster_num_unknown)
        elif isinstance(main_cluster_num_unknown, str):
            if all_shards_num == 5:
                main_cluster_num = random.choice([2, 3, 4])
            elif all_shards_num == 10:
                main_cluster_num = random.choice([4, 5, 6, 7, 8, 9])
            elif all_shards_num == 15:
                main_cluster_num = random.choice([7, 8, 9, 10, 11, 12, 13])
            elif all_shards_num == 20:
                main_cluster_num = random.choice([9, 10, 11, 12, 13, 14, 15, 16, 17, 18])
        else:
            main_cluster_num = main_cluster_num_unknown
        shards_train = []
        shards_test = []
        index_train, index_test = [], []
        sampleLst1 = [i for i in range(len(self.client_data[main_cluster]))]
        res1 = random.sample(sampleLst1, k=main_cluster_num)
        for idx in res1:
            shards_train.append(self.client_data[main_cluster][idx])
            index_train.append(main_cluster)

        test_original_num = [0 for i in range(self.cluster_num)]
        test_original_num[main_cluster] = main_cluster_num

        remain_shards_num = all_shards_num - main_cluster_num
        other_clusters_index = []

        for i in range(remain_shards_num):
            idx = random.randint(0, self.cluster_num - 1)
            if self.cluster_num > 1:
                while idx == main_cluster: idx = random.randint(0, self.cluster_num - 1)
            other_clusters_index.append(idx)
            test_original_num[idx] += 1

        test_new_num = Tools.test_data_amplify(test_original_num, 20)

        for cluster_index in other_clusters_index:
            idx1 = random.randint(0, len(self.client_data[cluster_index]) - 1)
            shards_train.append(self.client_data[cluster_index][idx1])
            index_train.append(cluster_index)

        for j in range(len(test_new_num)):
            if test_new_num[j] != 0:
                sampleLst2 = [i for i in range(len(self.test_data[j]))]
                res2 = random.sample(sampleLst2, k=test_new_num[j])
                for idx in res2:
                    shards_test.append(self.test_data[j][idx])
                    index_test.append(j)

        return shards_train, shards_test, index_train, index_test


    def get_latest_model_weights(self, mode):
        lst = []
        if mode == "inference":
            for i in range(self.cluster_num):
                lst.append(self.clusters[i].get_latest_weights())
        elif mode == "self_just":
            for i in range(self.cluster_num):
                lst.append(self.clusters_client_self_just[i].get_latest_weights())
        else:
            return lst
        return lst


    def build_cluster(self, cluster_name, index, pretrain_dataset, validation_dataset, test_dataset, cluster_build_lst=None, accs=None):

        if self.cluster_build: cluster_build_lst, accs = [], []
        cluster = DigitRecognitionCluster(cluster_config=self.cluster_config,
                                           name=cluster_name,
                                           index=index,
                                           timestamp=self.current_time,
                                           pretrain_dataset=pretrain_dataset,
                                           validation_dataset=validation_dataset,
                                           test_dataset=test_dataset)
        # self.model = model.Model(config=self.global_config)
        cluster.pre_training(self.model)
        acc = cluster.test_model_accuracy(self.model)
        self.cluster_acc_record[index].append(acc)
        print("cluster" + str(index) + ", accuracy" + str(acc))
        print("========================================")
        self.clusters[index] = cluster
        if self.cluster_build:
            cluster_build_lst.append(cluster)
            accs.append(acc)

    def get_log(self):
        return ""

    def get_cluster_and_client_acc(self):
        return self.cluster_acc_record, [], self.client_acc_record_wto_FT



def construct_test_data(test_data):
    test_all_shards = []
    for group in test_data:
        for shard in group: test_all_shards.append(shard)
    return Tools.construct_dataset_via_shards(test_all_shards)

if __name__ == "__main__":
    server = DigitRecognition_AsyncServer()