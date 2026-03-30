import copy
import pickle

import torch.cuda
import src.utils.Time as Time
import threading
from src.fedasync import ClusterManager, Client, ValidationModel, model

from src.utils import ModuleFindTool
from src.model import CNN, resnet
from src.dataset import FashionMNIST, cifar100, MiniImagenet
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import random
import src.utils.Tools as Tools
import sys
import traceback
import time, psutil
from memory_profiler import memory_usage, profile
import os


class AsyncServer:

    def __init__(self, global_config, server_config, cluster_config, client_config, justification_config, sequence, client_dump_path="", cluster_dump_path=""):

        self.dataset = None
        self.data_category = global_config["data_file"]
        self.label_num = 0
        self.test_max_num = 0
        self.validation_alpha1 = global_config["validation"]["validation_alpha1"]
        self.validation_alpha2 = global_config["validation"]["validation_alpha2"]
        self.softmax_para_lst = global_config["validation"]["softmax_para"]
        self.cluster_aggregation = global_config["cluster_aggregation"]
        self.cluster_num = global_config["cluster_num"]
        self.client_dump_path = client_dump_path
        self.cluster_dump_path = cluster_dump_path

        # policy
        policy_list = list(global_config["policy"])
        print(policy_list)
        self.inference_is_open = True if "inference" in policy_list else False
        self.client_contrast_is_open = True if "client_contrast" in policy_list else False
        self.client_self_just_is_open = True if "self_just" in policy_list else False
        self.use_sequence = True if "use_sequence" in policy_list else False
        self.big_client = True if "big_client" in policy_list else False
        self.cluster_same = True if "cluster_same" in policy_list else False
        self.cluster_build = True if "cluster_build" in policy_list else False
        self.client_distribution_not_change = True if "client_distribution_not_change" in policy_list else False

        if self.big_client:
            if not os.path.exists(client_dump_path):
                # 如果不存在，则创建路径
                os.makedirs(client_dump_path)

        if self.cluster_same or self.cluster_build:
            if not os.path.exists(cluster_dump_path):
                # 如果不存在，则创建路径
                os.makedirs(cluster_dump_path)


        if self.use_sequence:
            self.client_upload_sequence = sequence[0]
            self.initial_main_shards_sequence = sequence[1]
            self.serving_main_shards_sequence = sequence[2]

        # justification
        if self.client_self_just_is_open:
            self.justification_protocol = justification_config["Justification_protocol"]


        # server aggregation
        self.cluster_updating_policy = server_config["updating_policy"]
        self.cluster_updating_policy_para = server_config["policy_para"]
        self.begin_adjustment_epoch = server_config["begin_adjustment_epoch"]
        self.adjustment_confidence_level_lst = server_config["adjustment_confidence_level_lst"]

        print("Dataset: "+global_config["data_file"])
        if global_config["data_file"] == "FashionMNIST":
            self.dataset = FashionMNIST.FashionMNIST(self.cluster_num)  # FMNIST Dataset
            self.label_num = 10
            self.test_max_num = 80

        elif global_config["data_file"] == "CIFAR100":
            self.dataset = cifar100.Cifar100(self.cluster_num)
            self.label_num = 100
            self.test_max_num = 80

        elif global_config["data_file"] == "MiniImagenet":
            self.dataset = MiniImagenet.MiniImagenet(self.cluster_num)
            self.label_num = 100
            self.test_max_num = 90

        else:
            print("error in dataset name")
            return

        self.dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.T = server_config["epochs"]
        self.current_t = -1

        self.model = model.Model(config=global_config)
        if self.inference_is_open:
            self.inference_model = model.Model(config=global_config)
            self.inference_update_model = model.Model(config=global_config)
        if self.client_self_just_is_open:
            self.self_just_model = model.Model(config=global_config)
            self.self_just_update_model = model.Model(config=global_config)
        if self.client_contrast_is_open:
            self.contrast_model = model.Model(config=global_config)
            self.contrast_update_model = model.Model(config=global_config)

        self.pretraining_data = self.dataset.get_pretrained_data()
        self.client_data = self.dataset.get_client_data()
        self.validation_data = self.dataset.get_validation_data()
        self.test_data = self.dataset.get_test_dataset()
        test_all_shards = []
        for group in self.test_data:
            for shard in group: test_all_shards.append(shard)
        self.all_test_data = Tools.construct_dataset_via_shards(test_all_shards)

        # records
        self.cluster_acc_record = [[] for i in range(self.cluster_num)]
        self.log = ""

        # validation initialization
        self.validation_class = ValidationModel.ValidationModel(self.validation_data, self.label_num)

        # cluster initialization
        self.log += "Initializing clusters:"
        print("Initializing clusters:")
        self.clusters = dict()
        if not self.cluster_same:
            if self.cluster_build: cluster_build_lst, accs = [], []
            for i in range(self.cluster_num):
                cluster = ClusterManager.ClusterManager(self.current_t, cluster_config, self.pretraining_data[i], self.test_data[i], i)
                _, m = cluster.pre_training(self.model)
                self.log += m
                acc = cluster.test_model_accuracy(self.model)
                self.cluster_acc_record[i].append(acc)
                print("cluster"+str(i)+", accuracy"+str(acc))
                self.log += "cluster"+str(i)+", accuracy"+str(acc)+"\n"
                print("========================================")
                self.log += "========================================\n"
                self.clusters[i] = cluster
                if self.cluster_build:
                    cluster_build_lst.append(cluster)
                    accs.append(acc)
        else:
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
        self.client_acc_record = [[] for i in range(self.client_num)]  # record for fine-tuning data
        self.client_acc_record_wto_FT = [[] for i in range(self.client_num)]

        self.client_communication_upload_list = [0 for t in range(self.client_num)]
        self.client_communication_upload_list_epoch_base = [0 for t in range(self.T)] # record for communication upload
        self.client_communication_download_list = [0 for i in range(self.client_num)] # record for communication download
        self.client_communication_download_list_epoch_base = [0 for i in range(self.T)] # record for communication download
        self.client_computation_time_list = [0 for i in range(self.client_num)] # record for computation time
        self.client_computation_time_list_epoch_base = [0 for i in range(self.T)] # record for computation time
        self.client_computation_memory_list = [0 for i in range(self.client_num)] # record for computation memory
        self.client_computation_memory_list_epoch_base = [0 for i in range(self.T)] # record for computation memory

        # clients distribution record
        self.client_distribution_record = dict()

        initialized_weights = Tools.compute_weights(
            self.get_latest_model_weights("inference"), [(1/self.cluster_num) for i in range(self.cluster_num)])
        if self.client_self_just_is_open: clients_self_just_initialized_weights = self.get_latest_model_weights("inference")
        for client_idx in range(self.client_num):
            print("Initializing client "+str(client_idx))
            self.log += "Initializing client "+str(client_idx)+"\n"

            client = Client.Client(client_config, client_idx, self.cluster_num)
            main_cluster = client.get_main_cluster()
            if self.use_sequence:
                shards_train, shards_test, train_dataset_index, test_dataset_index = self.client_shards_split(
                    main_cluster, self.initial_main_shards_sequence[client_idx], self.client_all_shards_num)
            else:
                shards_train, shards_test, train_dataset_index, test_dataset_index = self.client_shards_split(main_cluster, self.client_main_cluster_num, self.client_all_shards_num)
            _, _, m = client.initialize(shards_train, shards_test, self.current_t, initialized_weights, self.inference_model, train_dataset_index, test_dataset_index)
            self.log += m
            propotion_list, m = client.get_local_dataset_index()
            self.client_distribution_record[client_idx] = dict()
            self.client_distribution_record[client_idx]["inference_original"] = [propotion_list]
            self.client_distribution_record[client_idx]["self_just_original"] = [propotion_list]
            if self.inference_is_open:
                self.client_distribution_record[client_idx]["inference"] = []
            print(m)
            self.log += m
            client_contrast = copy.deepcopy(client)
            if self.big_client:
                with open(client_dump_path+"client{0}".format(client_idx)+".pickle", 'wb') as f:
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
                print("***Initializing client " + str(client_idx)+" in client-self-just version")
                self.log += "***Initializing client " + str(client_idx) + " in client-self-just version\n"
                client = Client.Client(client_config, client_idx, self.cluster_num, client_self_just=True)
                _, _, m = client.initialize(shards_train, shards_test, self.current_t, clients_self_just_initialized_weights, self.self_just_model, train_dataset_index, test_dataset_index)
                self.log += m
                if self.big_client:
                    with open(client_dump_path + "client{0}-SJ".format(client_idx) + ".pickle", 'wb') as f:
                        pickle.dump(client, f, pickle.HIGHEST_PROTOCOL)
                        f.close()
                    del client
                else:
                    self.clients_self_just[client_idx] = client
                self.client_distribution_record[client_idx]["self_just"] = []

            print("========================================")
            self.log += "========================================\n"


        # stalenss control
        self.alpha = server_config["updater"]["params"]["alpha"]
        self.a = server_config["updater"]["params"]["a"]
        self.b = server_config["updater"]["params"]["b"]  # b: staleness bar
        self.r = server_config["updater"]["params"]["r"]

        # updating_dict
        self.updating_dict = dict()
        self.updating_dict[self.current_t] = dict()
        for i in range(self.cluster_num):
            self.updating_dict[self.current_t][i] = (1.0/self.cluster_num)
        self.global_staleness_threshold = global_config["global_staleness"]


        if self.client_self_just_is_open:
            self.cluster_acc_record_client_self_just = copy.deepcopy(self.cluster_acc_record)
            self.clusters_client_self_just = copy.deepcopy(self.clusters)
            self.client_acc_record_client_self_just = copy.deepcopy(self.client_acc_record)
            self.client_acc_record_wto_FT_client_self_just = copy.deepcopy(self.client_acc_record_wto_FT)

            self.client_communication_upload_list_client_self_just = copy.deepcopy(self.client_communication_upload_list)
            self.client_communication_upload_list_epoch_base_client_self_just = copy.deepcopy(self.client_communication_upload_list_epoch_base)
            self.client_communication_download_list_client_self_just = copy.deepcopy(self.client_communication_download_list)
            self.client_communication_download_list_epoch_base_client_self_just = copy.deepcopy(
                self.client_communication_download_list_epoch_base)
            self.client_computation_time_list_client_self_just = copy.deepcopy(self.client_computation_time_list)
            self.client_computation_time_list_epoch_base_client_self_just = copy.deepcopy(
                self.client_computation_time_list_epoch_base)
            self.client_computation_memory_list_client_self_just = copy.deepcopy(self.client_computation_memory_list)
            self.client_computation_memory_list_epoch_base_client_self_just = copy.deepcopy(
                self.client_computation_memory_list_epoch_base)

        if self.client_contrast_is_open:
            self.client_acc_record_client_contrast = copy.deepcopy(self.client_acc_record)

        # delete inference objects if inference is not open
        if not self.inference_is_open:
            del self.cluster_acc_record
            del self.clusters
            del self.clients
            del self.client_acc_record
            del self.client_acc_record_wto_FT
            del self.client_communication_upload_list
            del self.client_communication_upload_list_epoch_base
            del self.client_communication_download_list
            del self.client_communication_download_list_epoch_base
            del self.client_computation_time_list
            del self.client_computation_time_list_epoch_base
            del self.client_computation_memory_list
            del self.client_computation_memory_list_epoch_base

        if self.inference_is_open:
            self.cluster_client_loss_rst = [[] for i in range(self.cluster_num)]
            self.cluster_client_loss_difference_rst = [[] for i in range(self.cluster_num)]
            self.cluster_client_weights_difference_rst = [[] for i in range(self.cluster_num)]


        # run
        for t in range(self.T):
            print("\n***********************Epoch {0}***********************".format(t))
            self.log += "***********************Epoch {0}***********************\n".format(t)
            # self.one_round()
            try:
                self.one_round(t)
            except Exception as e:
                print("Exception occurs.")
                print(e)
                print(sys.exc_info())
                print('\n', '>>>' * 20)
                print(traceback.print_exc())
                self.log = self.log + str(e) + "\n" + str(sys.exc_info())+ "\n"+'>>>' * 20+str(traceback.print_exc())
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
        self.current_t += 1
        if self.use_sequence:
            client_idx = self.client_upload_sequence[epoch]
        else:
            client_idx = random.randint(0, self.client_num - 1)
        if self.use_sequence:
            shards_train, shards_test, train_dataset_index, test_dataset_index = self.client_shards_split(
                client_idx % self.cluster_num,
                self.serving_main_shards_sequence[epoch],
                self.client_all_shards_num)
        else:
            if self.client_distribution_not_change:
                if self.big_client:
                    if self.big_client:
                        with open(self.client_dump_path + "client{0}".format(client_idx) + ".pickle", "rb") as f:
                            client = pickle.load(f)
                            f.close()
                        shards_train, shards_test, train_dataset_index, test_dataset_index = self.client_shards_split_no_change(
                           client.train_dataset_index, client.test_dataset_index)
                        with open(self.client_dump_path + "client{0}".format(client_idx) + ".pickle", 'wb') as f:
                            pickle.dump(client, f, pickle.HIGHEST_PROTOCOL)
                            f.close()
                        del client
                    else:
                        shards_train, shards_test, train_dataset_index, test_dataset_index = self.client_shards_split_no_change(self.clients[client_idx].train_dataset_index, self.clients[client_idx].test_dataset_index)
            else:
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
            # process = psutil.Process()
            # before_memory = process.memory_info().rss
            t = time.perf_counter()
            # m = self.clients[client_idx].one_run(shards_train, shards_test, self.model, self.client_update_model, train_dataset_index, test_dataset_index, self.fine_tuning)
            # after_memory = process.memory_info().rss
            # memory_used = after_memory - before_memory
            wrapped_func = profile_memory_usage(client.one_run)
            peak_memory = wrapped_func(shards_train, shards_test, self.inference_model, self.inference_update_model, train_dataset_index, test_dataset_index, self.fine_tuning)
            time_used = time.perf_counter() - t
            self.client_computation_time_list[client_idx] += time_used
            self.client_computation_time_list_epoch_base[epoch] += time_used
            self.client_computation_memory_list[client_idx] += peak_memory
            self.client_computation_memory_list_epoch_base[epoch] += peak_memory
            propotion_list, _ = client.get_local_dataset_index()
            self.client_distribution_record[client_idx]["inference_original"].append(propotion_list)
            # self.log += m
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

            t = time.perf_counter()
            wrapped_func = profile_memory_usage(client.one_run)
            peak_memory = wrapped_func(shards_train, shards_test, self.self_just_model, self.self_just_update_model,
                                       train_dataset_index, test_dataset_index, self.fine_tuning)
            time_used = time.perf_counter() - t
            self.client_computation_time_list_client_self_just[client_idx] += time_used
            self.client_computation_time_list_epoch_base_client_self_just[epoch] += time_used
            self.client_computation_memory_list_client_self_just[client_idx] += peak_memory
            self.client_computation_memory_list_epoch_base_client_self_just[epoch] += peak_memory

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
            self.log += m
            if self.big_client:
                with open(self.client_dump_path+"client{0}-contrast".format(client_idx)+".pickle", 'wb') as f:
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
                main_cluster_num = random.choice([2,3,4])
            elif all_shards_num == 10:
                main_cluster_num = random.choice([4,5,6,7,8,9])
            elif all_shards_num == 15:
                main_cluster_num = random.choice([7,8,9,10,11,12,13])
            elif all_shards_num == 20:
                main_cluster_num = random.choice([9,10,11,12,13,14,15,16,17,18])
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

        remain_shards_num = all_shards_num-main_cluster_num
        other_clusters_index = []

        for i in range(remain_shards_num):
            idx = random.randint(0, self.cluster_num-1)
            if self.cluster_num > 1:
                while idx == main_cluster: idx = random.randint(0, self.cluster_num-1)
            other_clusters_index.append(idx)
            test_original_num[idx] += 1

        test_new_num = Tools.test_data_amplify(test_original_num, self.test_max_num)

        for cluster_index in other_clusters_index:
            idx1 = random.randint(0, len(self.client_data[cluster_index])-1)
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

    def client_shards_split_no_change(self, train_data_index_lst, test_data_index_lst):

        shards_train = []
        shards_test = []
        for cluster_index in train_data_index_lst:

            idx1 = random.randint(0, len(self.client_data[cluster_index]) - 1)
            shards_train.append(self.client_data[cluster_index][idx1])

        test_original_num = [0 for i in range(self.cluster_num)]
        for test_idx in test_data_index_lst:
            test_original_num[test_idx] += 1

        test_new_num = Tools.test_data_amplify(test_original_num, self.test_max_num)


        for j in range(len(test_new_num)):
            if test_new_num[j] != 0:
                sampleLst2 = [i for i in range(len(self.test_data[j]))]
                res2 = random.sample(sampleLst2, k=test_new_num[j])
                for idx in res2:
                    shards_test.append(self.test_data[j][idx])

        return shards_train, shards_test, train_data_index_lst, test_data_index_lst

    def get_all_model_weights(self, timestamp):
        lst = []
        for i in range(self.cluster_num):
            idx = Tools.get_nearest_timestamp(timestamp, self.clusters[i].get_time_lst())
            lst.append(self.clusters[i].get_weights_lst()[idx])
        return lst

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

    def get_cluster_and_client_acc(self):
        return self.cluster_acc_record, self.client_acc_record, self.client_acc_record_wto_FT

    def get_log(self):
        return self.log


    def one_run_inference(self, client_idx, epoch):
        print("client {0} uploads to server.".format(client_idx))
        self.log += "client {0} uploads to server.\n".format(client_idx)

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

        self.client_communication_upload_list_epoch_base[epoch] += sys.getsizeof(weights)
        self.client_communication_upload_list[client_idx] += sys.getsizeof(weights)

        clusters_weights = []

        for i in range(self.cluster_num):
            clusters_weights.append(self.clusters[i].get_latest_weights())
        distance, loss_rst, loss_difference_rst, model_difference_rst, m = self.validation_class.do_validation(weights, self.inference_model, clusters_weights, self.cluster_num, self.data_category, self.validation_alpha1, self.validation_alpha2)
        self.log += m

        print("initial distance" + str(distance))
        self.log += "initial distance" + str(distance) + "\n"

        new_distance = distance[::]
        if self.validation_method == 7:
            if self.data_category == "FashionMNIST" and (self.cluster_num == 4 or self.cluster_num == 3):
                count_of_zero = 0
                for ele in distance:
                    if ele < 0.01: count_of_zero += 1
                if count_of_zero <= 1:
                    for para in self.softmax_para_lst:
                        new_distance = Tools.softmax(new_distance, para)
                else:
                    print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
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
        self.log += "aggregation weights" + str(aggregation_weights) + "\n"
        print("distance_weights" + str(distance_weights))
        self.log += "distance_weights" + str(distance_weights) + "\n"

        # client_test
        acc = client.test(self.inference_model)
        self.client_acc_record[client_idx].append(acc)
        self.client_acc_record_wto_FT[client_idx].append(acc)
        print("client {0} uploads to server. Test accuracy: {1:.4f}".format(client_idx, acc))
        self.log += "client {0} uploads to server. Test accuracy: {1:.4f}\n".format(client_idx, acc)

        global_staleness = self.current_t - timestamp
        print("client {0} timestamp: {1}, global time: {2}, staleness: {3}".format(client_idx, timestamp, self.current_t, global_staleness))

        # If client is not too stale:
        if global_staleness < self.global_staleness_threshold:

            aggregation_cluster_idx = [i for i in range(self.cluster_num)]

            aggregation_models = []

            for i in range(self.cluster_num):
                if distance_weights[i] == 0:
                    self.cluster_acc_record[i].append(self.cluster_acc_record[i][-1])
                    print("cluster {0} stays.".format(i))
                    self.log += "cluster {0} stays.\n".format(i)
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
                                self.log += m
                            if l == 1:
                                f, m = Tools.normal_dist(self.cluster_client_loss_difference_rst[i], client_loss_difference_rst, confidence_level)
                                adjustment_flag = adjustment_flag and f
                                self.log += m
                            if l == 2:
                                f, m = Tools.normal_dist(self.cluster_client_weights_difference_rst[i], client_cluster_weight_difference, confidence_level)
                                adjustment_flag = adjustment_flag and f
                                self.log += m

                self.cluster_client_loss_rst[i].append(loss_rst[i])
                self.cluster_client_loss_difference_rst[i].append(loss_difference_rst[i])
                self.cluster_client_weights_difference_rst[i].append(
                    Tools.compute_weights_difference(self.clusters[i].get_latest_weights(), weights))

                if adjustment_flag == False:
                    self.cluster_acc_record[i].append(self.cluster_acc_record[i][-1])
                    print("cluster {0} stays because of adjustment failure.".format(i))
                    self.log += "cluster {0} stays because of adjustment failure.\n".format(i)
                    continue

                acc = self.clusters[i].test_model_accuracy(self.inference_model)

                if self.use_KD:
                    a = self.student_alpha
                    if self.cluster_aggregation == "KD":
                        a *= distance_weights[i]
                    weights, info = self.validation_class.teacher_student(weights, clusters_weights[i], self.inference_model, i,
                                                                          alpha=a, start=self.student_start)
                    self.log += info

                # This model should be updated
                print("cluster {0} is chosen to be updated. Before updating, testing acc: {1:.4f}".format(i, acc))
                self.log += "cluster {0} is chosen to be updated. Before updating, testing acc: {1:.4f}\n".format(i,
                                                                                                                  acc)
                staleness = self.clusters[i].get_latest_time() - timestamp
                if staleness < self.b:
                    s = 1
                else:
                    s = float(1 / ((self.a * (staleness - self.b)) + 1))
                alpha_1 = s * self.r  # staleness alpha. It should < r
                if self.cluster_aggregation == "KD":
                    alpha_2 = 1
                elif self.cluster_aggregation == "Cluster":
                    alpha_2 = distance_weights[i]  # distance alpha.
                else:
                    alpha_2 = 1
                alpha = self.alpha * alpha_1 * alpha_2

                model_lst = [self.clusters[i].get_latest_weights(), weights]
                aggregation_alpha = [1 - alpha, alpha]
                new_model = Tools.compute_weights(model_lst, aggregation_list=aggregation_alpha)
                self.clusters[i].training(self.current_t, new_model)
                # aggregation_models.append(new_model)

                acc = self.clusters[i].test_model_accuracy(self.inference_model)
                self.cluster_acc_record[i].append(acc)
                print("cluster {0} is updated. After updating, testing acc: {1:.4f}".format(i, acc))
                self.log += "cluster {0} is updated. After updating, testing acc: {1:.4f}\n".format(i, acc)


            # updating_dict
            for i in range(self.cluster_num):
                aggregation_models.append(self.clusters[i].get_latest_weights())
            self.updating_dict[self.current_t] = dict()
            for i in range(len(aggregation_cluster_idx)):
                self.updating_dict[self.current_t][aggregation_cluster_idx[i]] = aggregation_weights[i]


        else:
            # Client Too Stale. Use the aggregation rule as last time
            print("client {0} is too stale.".format(client_idx))
            self.log += "client {0} is too stale.\n".format(client_idx)

            aggregation_models = []
            aggregation_weights = []
            for k, v in self.updating_dict[timestamp].items():
                aggregation_weights.append(v)
                aggregation_models.append(self.clusters[k].get_latest_weights())

            self.updating_dict[self.current_t] = self.updating_dict[timestamp]
            for i in range(self.cluster_num):
                self.cluster_acc_record[i].append(self.cluster_acc_record[i][-1])

        client_new_model = Tools.compute_weights(aggregation_models, aggregation_weights)

        self.client_communication_download_list_epoch_base[epoch] += sys.getsizeof(client_new_model)
        self.client_communication_download_list[client_idx] += sys.getsizeof(client_new_model)

        t = time.perf_counter()
        client.shallow_update(client_new_model, self.current_t)
        time_used = time.perf_counter()-t
        self.client_computation_time_list[client_idx] += time_used
        self.client_computation_time_list_epoch_base[epoch] += time_used

        acc = client.test(self.inference_model)
        self.client_acc_record_wto_FT[client_idx].append(acc)
        print("client {0} aggregates global model. Without FT, test accuracy: {1:.4f}".format(client_idx, acc))
        self.log += "client {0} aggregates global model. Without FT, test accuracy: {1:.4f}\n".format(client_idx, acc)

        if self.big_client:
            with open(self.client_dump_path + "client{0}".format(client_idx) + ".pickle", 'wb') as f:
                pickle.dump(client, f, pickle.HIGHEST_PROTOCOL)
                f.close()
            del client

    def one_run_client_contrast(self, client_idx):
        print("client {0}-contrast uploads to server.".format(client_idx))
        self.log += "client {0}-contrast uploads to server.\n".format(client_idx)

        if self.big_client:
            with open(self.client_dump_path + "client{0}-contrast".format(client_idx) + ".pickle", "rb") as f:
                client = pickle.load(f)
                f.close()
        else:
            client = self.clients_contrast[client_idx]
        acc = client.test(self.contrast_model)
        self.client_acc_record_client_contrast[client_idx].append(acc)
        print("client_contrast {0} test accuracy: {1:.4f}".format(client_idx, acc))
        self.log += "client_contrast {0} test accuracy: {1:.4f}\n".format(client_idx, acc)

        if self.big_client:
            with open(self.client_dump_path + "client{0}-contrast".format(client_idx) + ".pickle", 'wb') as f:
                pickle.dump(client, f, pickle.HIGHEST_PROTOCOL)
                f.close()
            del client

    def one_run_client_self_just(self, client_idx, epoch):
        print("client {0}-SJ uploads to server.".format(client_idx))
        self.log += "client {0}-SJ uploads to server.\n".format(client_idx)

        if self.big_client:
            with open(self.client_dump_path + "client{0}-SJ".format(client_idx) + ".pickle", "rb") as f:
                client = pickle.load(f)
                f.close()
        else:
            client = self.clients_self_just[client_idx]

        timestamp = client.get_client_time()
        # client_test
        acc = client.test(self.self_just_model)
        self.client_acc_record_client_self_just[client_idx].append(acc)
        self.client_acc_record_wto_FT_client_self_just[client_idx].append(acc)

        weight = client.get_client_local_weight()

        self.client_communication_upload_list_client_self_just[client_idx] += sys.getsizeof(weight)
        self.client_communication_upload_list_epoch_base_client_self_just[epoch] += sys.getsizeof(weight)

        print("client_self_just {0} uploads to server. Test accuracy: {1:.4f}".format(client_idx, acc))
        self.log += "client_self_just {0} uploads to server. Test accuracy: {1:.4f}\n".format(client_idx, acc)

        global_staleness = self.current_t - timestamp
        print(
            "client_self_just {0} timestamp: {1}, global time: {2}, staleness: {3}".format(client_idx, timestamp,
                                                                                              self.current_t,
                                                                                              global_staleness))

        each_cluster_percentage = client.percentage_list
        self.client_distribution_record[client_idx]["self_just"].append(each_cluster_percentage)
        print("self-just distribution")
        distance_weights_just = [0 for i in range(self.cluster_num)]
        if self.justification_protocol == "ByInference":
            max_rst = max(each_cluster_percentage)
            ave_rst = sum(each_cluster_percentage) / len(each_cluster_percentage)
            for i in range(self.cluster_num):
                if each_cluster_percentage[i] < ave_rst:
                    distance_weights_just[i] = 0
                else:
                    distance_weights_just[i] = 1 / max_rst * each_cluster_percentage[i]
        elif self.justification_protocol == "ByTrueDistribution":
            distance_weights_just = each_cluster_percentage[::]
        else:
            print("Error in justification protocol")
            return
        # If client is not too stale:
        if global_staleness < self.global_staleness_threshold:

            for i in range(self.cluster_num):
                if each_cluster_percentage[i] == 0:
                    self.cluster_acc_record_client_self_just[i].append(self.cluster_acc_record_client_self_just[i][-1])
                    print("cluster_client_self_just {0} stays.".format(i))
                    self.log += "cluster_client_self_just {0} stays.\n".format(i)
                    continue

                acc = self.clusters_client_self_just[i].test_model_accuracy(self.self_just_model)

                # This model should be updated
                print("cluster_client_self_just {0} is chosen to be updated. Before updating, testing acc: {1:.4f}".format(i, acc))
                self.log += "cluster_client_self_just {0} is chosen to be updated. Before updating, testing acc: {1:.4f}\n".format(i,
                                                                                                                  acc)
                staleness = self.clusters_client_self_just[i].get_latest_time() - timestamp
                if staleness < self.b:
                    s = 1
                else:
                    s = float(1 / ((self.a * (staleness - self.b)) + 1))
                alpha_1 = s * self.r  # staleness alpha. It should < r
                if self.cluster_aggregation == "KD":
                    alpha_2 = 1
                elif self.cluster_aggregation == "Cluster":
                    alpha_2 = distance_weights_just[i]  # distance alpha.
                else:
                    alpha_2 = 1
                alpha = self.alpha * alpha_1 * alpha_2

                model_lst = [self.clusters_client_self_just[i].get_latest_weights(), weight]
                aggregation_alpha = [1 - alpha, alpha]
                new_model = Tools.compute_weights(model_lst, aggregation_list=aggregation_alpha)
                self.clusters_client_self_just[i].training(self.current_t, new_model)
                # aggregation_models.append(new_model)

                acc = self.clusters_client_self_just[i].test_model_accuracy(self.self_just_model)
                self.cluster_acc_record_client_self_just[i].append(acc)
                print("cluster_client_self_just {0} is updated. After updating, testing acc: {1:.4f}".format(i, acc))
                self.log += "cluster_client_self_just {0} is updated. After updating, testing acc: {1:.4f}\n".format(i, acc)
        else:
            print("client_self_just {0} is too stale".format(client_idx))
            self.log += "client_self_just {0} is too stale".format(client_idx)
            for i in range(self.cluster_num):
                self.cluster_acc_record_client_self_just[i].append(self.cluster_acc_record_client_self_just[i][-1])

        cluster_weights = self.get_latest_model_weights("self_just")
        for i in range(self.cluster_num):
            self.client_communication_download_list_epoch_base_client_self_just[epoch] += sys.getsizeof(cluster_weights[i])
            self.client_communication_download_list_client_self_just[client_idx] += sys.getsizeof(cluster_weights[i])

        t = time.perf_counter()
        client.shallow_update(cluster_weights, self.current_t)
        time_used = time.perf_counter() - t
        self.client_computation_time_list_client_self_just[client_idx] += time_used
        self.client_computation_time_list_epoch_base_client_self_just[epoch] += time_used

        acc = client.test(self.self_just_model)
        self.client_acc_record_wto_FT_client_self_just[client_idx].append(acc)
        print("client_self_just {0} aggregates global model. Without FT, test accuracy: {1:.4f}".format(client_idx, acc))
        self.log += "client_self_just {0} aggregates global model. Without FT, test accuracy: {1:.4f}\n".format(client_idx, acc)

        if self.big_client:
            with open(self.client_dump_path + "client{0}-SJ".format(client_idx) + ".pickle", 'wb') as f:
                pickle.dump(client, f, pickle.HIGHEST_PROTOCOL)
                f.close()
            del client

def profile_memory_usage(func):
    def wrapper(*args, **kwargs):
        memory_usage_result = memory_usage((func, args, kwargs), interval=0.1, max_usage=True)
        return memory_usage_result
    return wrapper

if __name__=="__main__":
    print()