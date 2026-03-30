import os
import sys
# 把当前文件所在文件夹的父文件夹路径加入到PYTHONPATH
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.utils.ConfigManager import *
import copy
from src.fedasync import AsyncServer
import os
import csv
import pickle

def write_client_file(log_path_0, log_path_1, log_path_2, acc_lst):
    file0 = open(log_path_0, 'w', encoding='utf-8', newline='')
    file1 = open(log_path_1, 'w', encoding='utf-8', newline='')
    csv_writer = csv.writer(file1)
    csv_writer.writerow([f'Client', 'Accuracy'])
    before = []
    after = []
    for i in range(len(acc_lst)):
        lst = ["client" + str(i)]
        lst.extend(acc_lst[i])
        csv_writer.writerow(lst)
        for j in range(len(acc_lst[i])):
            if j % 2 == 0:
                if j//2 >= len(before):
                    before.append([acc_lst[i][j]])
                else:
                    before[j//2].append(acc_lst[i][j])
            else:
                if j//2 >= len(after):
                    after.append([acc_lst[i][j]])
                else:
                    after[j//2].append(acc_lst[i][j])
    before = [sum(ele)/len(ele) for ele in before]
    after = [sum(ele)/len(ele) for ele in after]
    before.insert(0, "Before")
    after.insert(0, "After")
    file1.close()

    csv_writer = csv.writer(file0)
    write_row = ["Client"]
    write_row.extend(["Session {0}".format(i) for i in range(len(before))])
    csv_writer.writerow(write_row)
    csv_writer.writerow(before)
    csv_writer.writerow(after)
    file0.close()

    file = open(log_path_2, 'w', encoding='utf-8', newline='')
    csv_writer = csv.writer(file)
    all_lst = []
    max_num_difference = 0
    for i in range(len(acc_lst)):
        lst = ["client" + str(i)]
        j = 0
        sum_difference = 0
        num_difference = 0
        if len(acc_lst[i]) == 0: continue
        while j < len(acc_lst[i]):
            difference = float(acc_lst[i][j + 1]) - float(acc_lst[i][j])
            sum_difference += difference
            num_difference += 1
            j += 2
            lst.append("{0:.4f}".format(difference))
        if num_difference > max_num_difference: max_num_difference = num_difference
        lst.insert(1, "{0:.4f}".format(sum_difference / num_difference))
        all_lst.append(lst)
    title_lst = ["Client"]
    for i in range(max_num_difference):
        title_lst.append("Session " + str(i))
    all_lst.insert(0, title_lst)
    for i in range(len(all_lst)):
        csv_writer.writerow(all_lst[i])
    file.close()

def write_client_contrast(log_path, acc_lst):
    file = open(log_path, 'w', encoding='utf-8', newline='')
    csv_writer = csv.writer(file)
    csv_writer.writerow([f'Client', 'Accuracy'])
    for i in range(len(acc_lst)):
        lst = ["client" + str(i)]
        lst.extend(acc_lst[i])
        csv_writer.writerow(lst)

def write_client_file_full_cluster(log_path_1, acc_lst):
    file = open(log_path_1, 'w', encoding='utf-8', newline='')
    csv_writer = csv.writer(file)
    csv_writer.writerow([f'Client', 'Accuracy'])
    for i in range(len(acc_lst)):
        if len(acc_lst[i]) == 0: continue
        acc_per_cluster = []
        for k in range(len(acc_lst[i][0])):
            acc_per_cluster.append(["client" + str(i)+" cluster"+str(k)])
        for j in range(len(acc_lst[i])): # acc_lst[i][j] = [cluster 1 acc, cluster 2 acc, ...]
            for k in range(len(acc_lst[i][j])):
                if acc_lst[i][j][k] > 0:
                    acc_per_cluster[k].append(acc_lst[i][j][k])
        for lst in acc_per_cluster:
            csv_writer.writerow(lst)
    file.close()


import matplotlib.pyplot as plt
def draw_client(experiment_path: str, acc_lst=None, judge=False, acc_lst_contrast=None, acc_lst_cluster = None, acc_lst_self_just = None):
    before = []
    after = []
    if acc_lst != None:
        for i in range(len(acc_lst)):
            for j in range(len(acc_lst[i])):
                if j % 2 == 0:
                    if j // 2 >= len(before):
                        before.append([acc_lst[i][j]])
                    else:
                        before[j // 2].append(acc_lst[i][j])
                else:
                    if j // 2 >= len(after):
                        after.append([acc_lst[i][j]])
                    else:
                        after[j // 2].append(acc_lst[i][j])
        before = [sum(ele) / len(ele) for ele in before]
        after = [sum(ele) / len(ele) for ele in after]

    self_just_before = []
    self_just_after = []
    if acc_lst_self_just != None:
        for i in range(len(acc_lst_self_just)):
            for j in range(len(acc_lst_self_just[i])):
                if j % 2 == 0:
                    if j // 2 >= len(self_just_before):
                        self_just_before.append([acc_lst_self_just[i][j]])
                    else:
                        self_just_before[j // 2].append(acc_lst_self_just[i][j])
                else:
                    if j // 2 >= len(self_just_after):
                        self_just_after.append([acc_lst_self_just[i][j]])
                    else:
                        self_just_after[j // 2].append(acc_lst_self_just[i][j])
        self_just_before = [sum(ele) / len(ele) for ele in self_just_before]
        self_just_after = [sum(ele) / len(ele) for ele in self_just_after]

    cluster_before = []
    cluster_after = []
    if acc_lst_cluster != None:
        cluster_full_lst = []
        for i in range(len(acc_lst_cluster)):
            if len(acc_lst_cluster[i]) == 0: continue
            acc_per_cluster = []
            for k in range(len(acc_lst_cluster[i][0])):
                acc_per_cluster.append([])
            for j in range(len(acc_lst_cluster[i])):  # acc_lst[i][j] = [cluster 1 acc, cluster 2 acc, ...]
                for k in range(len(acc_lst_cluster[i][j])):
                    if acc_lst_cluster[i][j][k] > 0:
                        acc_per_cluster[k].append(acc_lst_cluster[i][j][k])
            for lst in acc_per_cluster:
                cluster_full_lst.append(lst)

        for i in range(len(cluster_full_lst)):
            for j in range(len(cluster_full_lst[i])):
                if j % 2 == 0:
                    if j // 2 >= len(cluster_before):
                        cluster_before.append([cluster_full_lst[i][j]])
                    else:
                        cluster_before[j // 2].append(cluster_full_lst[i][j])
                else:
                    if j // 2 >= len(cluster_after):
                        cluster_after.append([cluster_full_lst[i][j]])
                    else:
                        cluster_after[j // 2].append(cluster_full_lst[i][j])
        cluster_before = [sum(ele) / len(ele) for ele in cluster_before]
        cluster_after = [sum(ele) / len(ele) for ele in cluster_after]


    contrast = list()
    if acc_lst_contrast != None:
        for i in range(len(acc_lst_contrast)):
            for j in range(len(acc_lst_contrast[i])):
                if j >= len(contrast):
                    contrast.append([acc_lst_contrast[i][j]])
                else:
                    contrast[j].append(acc_lst_contrast[i][j])
        contrast = [sum(ele) / len(ele) for ele in contrast]

    sesssion_num = 10
    interval = int(len(before)/sesssion_num)
    interval_cluster = int(len(cluster_before)/sesssion_num)
    interval_self_just = int(len(self_just_before)/sesssion_num)
    if interval == 0:
        interval = max(interval_cluster, interval_self_just)
    sessions_small, before_small, after_small, contrast_small, cluster_before_small, cluster_after_small, self_just_before_small, self_just_after_small = [], [], [], [], [], [], [], []
    for count in range(sesssion_num):
        if count == 0:
            sessions_small.append("S 0")
            if len(before) > 0:
                before_small.append(before[0])
                after_small.append(after[0])
            if len(contrast) > 0:
                contrast_small.append(contrast[0])
            if len(cluster_before) > 0:
                cluster_before_small.append(cluster_before[0])
                cluster_after_small.append(cluster_after[0])
            if len(self_just_before) > 0:
                self_just_before_small.append(self_just_before[0])
                self_just_after_small.append(self_just_after[0])
        sessions_small.append("S {0}".format(int((count+0.5)*interval)))
        if len(before) > 0:
            this_before = sum(before[interval*count: interval*(count+1)])/interval
            this_after = sum(after[interval*count: interval*(count+1)])/interval
            before_small.append(this_before)
            after_small.append(this_after)
        if acc_lst_contrast != None:
            this_contrast = sum(contrast[interval*count: interval*(count+1)])/interval
            contrast_small.append(this_contrast)
        if len(cluster_before) > 0:
            this_cluster_before = sum(cluster_before[interval_cluster * count: interval_cluster * (count + 1)]) / interval_cluster
            this_cluster_after = sum(cluster_after[interval_cluster * count: interval_cluster * (count + 1)]) / interval_cluster
            if len(cluster_before_small) > 0:
                cluster_before_small.append(this_cluster_before)
                cluster_after_small.append(this_cluster_after)
        if len(self_just_before) > 0:
            this_self_just_before = sum(self_just_before[interval_self_just * count: interval_self_just * (count + 1)]) / interval_self_just
            this_self_just_after = sum(self_just_after[interval_self_just * count: interval_self_just * (count + 1)]) / interval_self_just
            if len(self_just_before_small) > 0:
                self_just_before_small.append(this_self_just_before)
                self_just_after_small.append(this_self_just_after)

    if len(before) > 0:
        plt.plot(sessions_small, before_small, c='red', marker='+', linestyle='-', label='before')
        plt.plot(sessions_small, after_small, c='green', marker='+', linestyle='-', label='after')
    if acc_lst_contrast != None:
        plt.plot(sessions_small, contrast_small, c='blue', marker='o', linestyle=':', label='contrast')
    if len(cluster_before) > 0:
        plt.plot(sessions_small, cluster_before_small, c='yellow', marker='s', linestyle='-.', label='cluster-before')
        plt.plot(sessions_small, cluster_after_small, c='magenta', marker='s', linestyle='-.', label='cluster-after')
    if len(self_just_before) > 0:
        plt.plot(sessions_small, self_just_before_small, c='black', marker='*', linestyle='--', label='self-just-before')
        plt.plot(sessions_small, self_just_after_small, c='cyan', marker='*', linestyle='--', label='self-just-after')

    # 设置图例并且设置图例的字体及大小
    font1 = {'family': 'Times New Roman', 'weight': 'normal', 'size': 10}
    plt.xticks(fontproperties='Times New Roman', fontsize=10)
    plt.yticks(fontproperties='Times New Roman', fontsize=10)

    file_name = experiment_path.split("/")[-2]
    if judge:
        plt.title(file_name + " client acc judge", font1)
    else:
        plt.title(file_name + " client acc", font1)
    plt.legend()

    plt.xlabel(u'Session', font1)
    plt.ylabel(u'Accuracy', font1)

    # 图例展示位置，数字代表第几象限
    plt.legend(loc=4, prop=font1)

    if judge:
        save_path = "../results/" + experiment_path + "/"+file_name + "-client-acc-judge.png"
    else:
        save_path = "../results/" + experiment_path + "/"+file_name + "-client-acc.png"
    plt.savefig(save_path)
    plt.cla()

def draw_cluster(cluster_lst, experiment_path, judge=False, cluster=False, self_just = False):
    length = len(cluster_lst[0])
    epoch_num = 10
    cluster_all = []
    for i in range(length):
        this_sum = 0
        for j in range(len(cluster_lst)):
            this_sum += cluster_lst[j][i]
        this_ave = this_sum / len(cluster_lst)
        cluster_all.append(this_ave)

    interval = int(length/epoch_num)
    cluster_small = [[] for i in range(len(cluster_lst))]
    cluster_all_small = []
    epoch_small = []
    names = ["cluster {0}".format(i) for i in range(len(cluster_lst))]
    for count in range(epoch_num):
        if count == 0:
            epoch_small.append("E 0")
            for i in range(len(cluster_lst)):
                cluster_small[i].append(cluster_lst[i][0])
            cluster_all_small.append(cluster_all[0])

        epoch_small.append("E {0}".format(int((count+0.5)*interval)))
        for i in range(len(cluster_lst)):
            c = sum(cluster_lst[i][interval * count: interval * (count + 1)]) / interval
            cluster_small[i].append(c)
        c = sum(cluster_all[interval * count: interval * (count + 1)]) / interval
        cluster_all_small.append(c)

    marker_lst = ['*', "+", "o", "s"]
    line_style_lst = ['-', '--', '-.', ':']
    color_lst = ['g', 'r', 'c', 'm', 'y', 'k', 'w', 'b']

    for i in range(len(cluster_small)):
        plt.plot(epoch_small, cluster_small[i], c=color_lst[i], marker=marker_lst[i % 4],
                 linestyle=line_style_lst[i % 4], label=names[i])
    plt.plot(epoch_small, cluster_all_small, linewidth=3.0, c = 'black', marker = "*", linestyle='-', label="average")

    print(epoch_small)
    print(cluster_all_small)
    for lst in cluster_small:
        print(lst)

    # 设置图例并且设置图例的字体及大小
    font1 = {'family': 'Times New Roman', 'weight': 'normal', 'size': 10}
    plt.xticks(fontproperties='Times New Roman', fontsize=10)
    plt.yticks(fontproperties='Times New Roman', fontsize=10)

    file_name = experiment_path.split("/")[-2]
    if cluster:
        plt.title(file_name + " cluster acc full cluster", font1)
    else:
        if self_just:
            plt.title(file_name + " cluster acc self just", font1)
        else:
            if judge:
                plt.title(file_name + " cluster acc judge", font1)
            else:
                plt.title(file_name + " cluster acc", font1)
    plt.legend()

    plt.xlabel(u'Epoch', font1)
    plt.ylabel(u'Accuracy', font1)

    # 图例展示位置，数字代表第几象限
    plt.legend(loc=4, prop=font1)

    if cluster:
        save_path = "../results/" + experiment_path + "/" + file_name + "-cluster-full-cluster.png"
    else:
        if self_just:
            save_path = "../results/" + experiment_path + "/" + file_name + "-cluster-self-just.png"
        else:
            if judge:
                save_path = "../results/" + experiment_path + "/"+file_name + "-cluster-acc-judge.png"
            else:
                save_path = "../results/" + experiment_path + "/"+file_name + "-cluster-acc.png"

    plt.savefig(save_path)
    plt.cla()

def write_single_epoch_csv_file(lst, log_path):
    file = open(log_path, 'w', encoding='utf-8', newline='')
    csv_writer = csv.writer(file)
    epochrow = []
    for i in range(len(lst)):
        epochrow.append("Epoch {0}".format(i))
    csv_writer.writerow(epochrow)
    csv_writer.writerow(lst)
    file.close()

def write_single_client_csv_file(lst, log_path):
    file = open(log_path, 'w', encoding='utf-8', newline='')
    csv_writer = csv.writer(file)
    for i in range(len(lst)):
        epochrow = ["Client {}".format(i), lst[i]]
        csv_writer.writerow(epochrow)
    file.close()

def write_client_system_value(upload_client, upload_epoch, download_client, download_epoch, time_client, time_epoch, memory_client, memory_epoch,
                              lp_upload_c, lp_upload_e, lp_download_c, lp_download_e, lp_time_c, lp_time_e, lp_memory_c, lp_memory_e):
    write_single_client_csv_file(upload_client, lp_upload_c)
    write_single_client_csv_file(download_client, lp_download_c)
    write_single_client_csv_file(time_client, lp_time_c)
    write_single_client_csv_file(memory_client, lp_memory_c)

    write_single_epoch_csv_file(upload_epoch, lp_upload_e)
    write_single_epoch_csv_file(download_epoch, lp_download_e)
    write_single_epoch_csv_file(time_epoch, lp_time_e)
    write_single_epoch_csv_file(memory_epoch, lp_memory_e)

def write_client_distribution_list(distribution_dict, path, inference = True, self_just = True):
    if not inference and not self_just: return
    file = open(path, 'w', encoding='utf-8', newline='')
    csv_writer = csv.writer(file)
    if inference and self_just:
        csv_writer.writerow([f'Client', 'True Percentage', 'inference', 'self-just'])
        for client, v in distribution_dict.items():
            print(client, v)
            lst = [client]
            true_pp_lst = v["inference_original"]
            inference_pp_lst = v["inference"]
            sj_pp_lst = v["self_just"]
            for i in range(0, len(true_pp_lst)-1):
                lst.append(true_pp_lst[i])
                lst.append(inference_pp_lst[i])
                lst.append(sj_pp_lst[i])
            print(lst)
            csv_writer.writerow(lst)
    else:
        if inference:
            csv_writer.writerow([f'Client', 'True Percentage', 'inference'])
            for client, v in distribution_dict.items():
                lst = [client]
                true_pp_lst = v["inference_original"]
                inference_pp_lst = v["inference"]
                for i in range(0, len(true_pp_lst) - 1):
                    lst.append(true_pp_lst[i])
                    lst.append(inference_pp_lst[i])
                csv_writer.writerow(lst)
        else:
            if self_just:
                csv_writer.writerow([f'Client', 'True Percentage', 'self-just'])
                for client, v in distribution_dict.items():
                    lst = [client]
                    true_pp_lst = v["self_just_original"]
                    sj_pp_lst = v["self_just"]
                    for i in range(0, len(true_pp_lst) - 1):
                        lst.append(true_pp_lst[i])
                        lst.append(sj_pp_lst[i])
                    csv_writer.writerow(lst)
            else:
                file.close()
                return
    file.close()

import argparse
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config_path', type=str, default='config/fmnist/fmnist-4cluster.json')
    parser.add_argument('--os_setting', type=str, default="3")
    parser.add_argument('--sequence_file_path', type=str, default="")
    parser.add_argument('--experiment_path', type=str, default="")
    args = parser.parse_args()
    return args

if __name__ == "__main__":

    args = parse_args()
    config_file = args.config_path
    os_setting = args.os_setting
    sequence_file_path = args.sequence_file_path
    experiment_path = args.experiment_path

    os.environ["CUDA_VISIBLE_DEVICES"] = os_setting
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:256"

    config = getConfig(config_file)
    global_config = copy.deepcopy(config['global'])
    server_config = copy.deepcopy(config['server'])
    client_config = copy.deepcopy(config['client'])
    cluster_config = copy.deepcopy(config['cluster'])
    justification_config = copy.deepcopy(config['justification'])

    sequence = []
    if sequence_file_path == "FMNIST-4cluster" or sequence_file_path == "CIFAR100-4cluster":
        pass
    elif sequence_file_path != "":
        with open('../../' + sequence_file_path, "rb") as f:
            sequence = pickle.load(f)
    else:
        pass

    # 实验路径相关
    if not global_config["experiment"].endswith("/"):
        global_config["experiment"] = global_config["experiment"] + "/"
    if not os.path.exists("../results/" + global_config["experiment"]):
        os.makedirs("../results/" + global_config["experiment"])

    client_dump_path = "../results/client_dump/"+global_config["experiment"]
    cluster_dump_path = "../results/cluster_dump/"+sequence_file_path

    server = AsyncServer.AsyncServer(global_config, server_config, cluster_config, client_config, justification_config, sequence, client_dump_path, cluster_dump_path)

    log = server.get_log()

    log_path = "../results/" + global_config["experiment"] + "log.txt"
    file = open(log_path, "w")
    file.write(log)
    file.close()

    distribution_path = "../results/" + global_config["experiment"] + "client distribution.csv"
    write_client_distribution_list(server.client_distribution_record, distribution_path, server.inference_is_open, server.client_self_just_is_open)

    log_path = "../results/" + global_config["experiment"] + "config.json"
    jsonfile = open('../../' + config_file, "r")
    json_context = jsonfile.read()
    jsonfile.close()
    copy_file = open(log_path, "w")
    copy_file.write(json_context)
    copy_file.close()

    if server.inference_is_open:
        cluster_acc_record, client_acc_record, client_acc_record_wto_FT = server.get_cluster_and_client_acc()

        log_path = "../results/" + global_config["experiment"] + "cluster-accuracy.csv"
        file = open(log_path, 'w', encoding='utf-8', newline='')
        csv_writer = csv.writer(file)
        epochrow = ["Epoch"]
        for i in range(len(cluster_acc_record[0])):
            epochrow.append("Epoch {0}".format(i))
        csv_writer.writerow(epochrow)
        for i in range(len(cluster_acc_record)):
            lst = ["cluster "+str(i)]
            lst.extend(cluster_acc_record[i])
            csv_writer.writerow(lst)
        file.close()

        if server.client_fine_tune:
            log_path_0 = "../results/" + global_config["experiment"] + "client-accuracy-separate-FT.csv"
            log_path_1 = "../results/" + global_config["experiment"] + "client-accuracy-FT.csv"
            log_path_2 = "../results/" + global_config["experiment"] + "client-accuracy-difference-FT.csv"
            write_client_file(log_path_0, log_path_1, log_path_2, client_acc_record)

        log_path_0 = "../results/" + global_config["experiment"] + "client-accuracy-separate-no-FT.csv"
        log_path_1 = "../results/" + global_config["experiment"] + "client-accuracy-no-FT.csv"
        log_path_2 = "../results/" + global_config["experiment"] + "client-accuracy-difference-no-FT.csv"
        write_client_file(log_path_0, log_path_1, log_path_2, client_acc_record_wto_FT)

        cluster_client_loss_rst = server.cluster_client_loss_rst
        log_path = "../results/" + global_config["experiment"] + "cluster_client_loss_rst.csv"
        file = open(log_path, 'w', encoding='utf-8', newline='')
        csv_writer = csv.writer(file)
        epochrow = ["Epoch"]
        for i in range(len(cluster_client_loss_rst[0])):
            epochrow.append("Epoch {0}".format(i))
        csv_writer.writerow(epochrow)
        for i in range(len(cluster_client_loss_rst)):
            lst = ["cluster " + str(i)]
            lst.extend(cluster_client_loss_rst[i])
            csv_writer.writerow(lst)
        file.close()

        cluster_client_loss_difference_rst = server.cluster_client_loss_difference_rst
        log_path = "../results/" + global_config["experiment"] + "cluster_client_loss_difference_rst.csv"
        file = open(log_path, 'w', encoding='utf-8', newline='')
        csv_writer = csv.writer(file)
        epochrow = ["Epoch"]
        for i in range(len(cluster_client_loss_difference_rst[0])):
            epochrow.append("Epoch {0}".format(i))
        csv_writer.writerow(epochrow)
        for i in range(len(cluster_client_loss_difference_rst)):
            lst = ["cluster " + str(i)]
            lst.extend(cluster_client_loss_difference_rst[i])
            csv_writer.writerow(lst)
        file.close()

        cluster_client_weights_difference_rst = server.cluster_client_weights_difference_rst
        log_path = "../results/" + global_config["experiment"] + "cluster_client_weights_difference_rst.csv"
        file = open(log_path, 'w', encoding='utf-8', newline='')
        csv_writer = csv.writer(file)
        epochrow = ["Epoch"]
        for i in range(len(cluster_client_weights_difference_rst[0])):
            epochrow.append("Epoch {0}".format(i))
        csv_writer.writerow(epochrow)
        for i in range(len(cluster_client_weights_difference_rst)):
            lst = ["cluster " + str(i)]
            lst.extend(cluster_client_weights_difference_rst[i])
            csv_writer.writerow(lst)
        file.close()

        upload_client, upload_epoch = server.client_communication_upload_list, server.client_communication_upload_list_epoch_base
        download_client, download_epoch = server.client_communication_download_list, server.client_communication_download_list_epoch_base
        time_client, time_epoch = server.client_computation_time_list, server.client_computation_time_list_epoch_base
        memory_client, memory_epoch = server.client_computation_memory_list, server.client_computation_memory_list_epoch_base
        log_path_upload_c = "../results/" + global_config["experiment"] + "upload_client.csv"
        log_path_upload_e = "../results/" + global_config["experiment"] + "upload_epoch.csv"
        log_path_download_c = "../results/" + global_config["experiment"] + "download_client.csv"
        log_path_download_e = "../results/" + global_config["experiment"] + "download_epoch.csv"
        log_path_time_c = "../results/" + global_config["experiment"] + "time_client.csv"
        log_path_time_e = "../results/" + global_config["experiment"] + "time_epoch.csv"
        log_path_memory_c = "../results/" + global_config["experiment"] + "memory_client.csv"
        log_path_memory_e = "../results/" + global_config["experiment"] + "memory_epoch.csv"
        write_client_system_value(upload_client, upload_epoch, download_client, download_epoch, time_client, time_epoch, memory_client, memory_epoch,
                                  log_path_upload_c, log_path_upload_e, log_path_download_c, log_path_download_e, log_path_time_c, log_path_time_e, log_path_memory_c, log_path_memory_e)



    if server.client_self_just_is_open:
        cluster_acc_record = server.cluster_acc_record_client_self_just
        client_acc_record = server.client_acc_record_client_self_just
        client_acc_record_wto_FT = server.client_acc_record_wto_FT_client_self_just

        log_path = "../results/" + global_config["experiment"] + "cluster-accuracy-client-self-just.csv"
        file = open(log_path, 'w', encoding='utf-8', newline='')
        csv_writer = csv.writer(file)
        epochrow = ["Epoch"]
        for i in range(len(cluster_acc_record[0])):
            epochrow.append("Epoch {0}".format(i))
        csv_writer.writerow(epochrow)
        for i in range(len(cluster_acc_record)):
            lst = ["cluster " + str(i)]
            lst.extend(cluster_acc_record[i])
            csv_writer.writerow(lst)
        file.close()


        log_path_0 = "../results/" + global_config["experiment"] + "client-accuracy-separate-no-FT-self-just.csv"
        log_path_1 = "../results/" + global_config["experiment"] + "client-accuracy-no-FT-client-self-just.csv"
        log_path_2 = "../results/" + global_config["experiment"] + "client-accuracy-difference-no-FT-client-self-just.csv"

        write_client_file(log_path_0, log_path_1, log_path_2, client_acc_record_wto_FT)

        upload_client, upload_epoch = server.client_communication_upload_list_client_self_just, server.client_communication_upload_list_epoch_base_client_self_just
        download_client, download_epoch = server.client_communication_download_list_client_self_just, server.client_communication_download_list_epoch_base_client_self_just
        time_client, time_epoch = server.client_computation_time_list_client_self_just, server.client_computation_time_list_epoch_base_client_self_just
        memory_client, memory_epoch = server.client_computation_memory_list_client_self_just, server.client_computation_memory_list_epoch_base_client_self_just
        log_path_upload_c = "../results/" + global_config["experiment"] + "upload_client_client_just.csv"
        log_path_upload_e = "../results/" + global_config["experiment"] + "upload_epoch_client_just.csv"
        log_path_download_c = "../results/" + global_config["experiment"] + "download_client_client_just.csv"
        log_path_download_e = "../results/" + global_config["experiment"] + "download_epoch_client_just.csv"
        log_path_time_c = "../results/" + global_config["experiment"] + "time_client_client_just.csv"
        log_path_time_e = "../results/" + global_config["experiment"] + "time_epoch_client_just.csv"
        log_path_memory_c = "../results/" + global_config["experiment"] + "memory_client_client_just.csv"
        log_path_memory_e = "../results/" + global_config["experiment"] + "memory_epoch_client_just.csv"
        write_client_system_value(upload_client, upload_epoch, download_client, download_epoch, time_client, time_epoch,
                                  memory_client, memory_epoch,
                                  log_path_upload_c, log_path_upload_e, log_path_download_c, log_path_download_e,
                                  log_path_time_c, log_path_time_e, log_path_memory_c, log_path_memory_e)

    client_acc_record_cluster_no_FT = None
    client_acc_record_self_just_no_FT = None
    client_acc_record_wto_FT = None

    if server.client_self_just_is_open:
        client_acc_record_self_just_no_FT = server.client_acc_record_wto_FT_client_self_just
    if server.inference_is_open:
        client_acc_record_wto_FT = server.client_acc_record_wto_FT

    if server.client_contrast_is_open:
        client_acc_record_contrast = server.client_acc_record_client_contrast
        log_path = "../results/" + global_config["experiment"] + "client-accuracy-contrast.csv"
        write_client_contrast(log_path, client_acc_record_contrast)

        draw_client(acc_lst=server.client_acc_record_wto_FT, experiment_path=global_config["experiment"], judge=False, acc_lst_contrast=client_acc_record_contrast, acc_lst_cluster=client_acc_record_cluster_no_FT, acc_lst_self_just=client_acc_record_self_just_no_FT)

    else:
        if server.inference_is_open:
            draw_client(acc_lst=client_acc_record_wto_FT, experiment_path=global_config["experiment"], judge=False, acc_lst_cluster=client_acc_record_cluster_no_FT, acc_lst_self_just=client_acc_record_self_just_no_FT)
        else:
            draw_client(acc_lst=client_acc_record_wto_FT, experiment_path=global_config["experiment"], judge=False,
                        acc_lst_cluster=client_acc_record_cluster_no_FT,
                        acc_lst_self_just=client_acc_record_self_just_no_FT)

    if server.inference_is_open:
        draw_cluster(cluster_lst=server.cluster_acc_record, experiment_path=global_config["experiment"], judge=False)

    if server.client_self_just_is_open:
        draw_cluster(cluster_lst=server.cluster_acc_record_client_self_just, experiment_path=global_config["experiment"],
                     judge=False, cluster=False, self_just=True)




