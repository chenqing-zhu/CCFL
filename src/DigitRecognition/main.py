import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import copy
import pickle

from src.utils.ConfigManager import *
from src.DigitRecognition.DigitRecognition_Asyncserver import DigitRecognition_AsyncServer
import argparse

from src.fl.main import (
    write_client_distribution_list,
    write_client_file,
    write_client_contrast,
    draw_client,
    draw_cluster
)
import csv

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config_path', type=str, default='config/icml_ablation_study/digit_recognition/digit_recognition.json')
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
    student_config = copy.deepcopy(config['student'])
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
    if experiment_path != "":
        global_config["experiment"] = experiment_path
    if not global_config["experiment"].endswith("/"):
        global_config["experiment"] = global_config["experiment"] + "/"
    if not os.path.exists("../results/" + global_config["experiment"]):
        os.makedirs("../results/" + global_config["experiment"])

    client_dump_path = "../results/client_dump/"+global_config["experiment"]
    cluster_dump_path = "../results/cluster_dump/"+sequence_file_path


    server = DigitRecognition_AsyncServer(global_config, server_config, cluster_config, client_config, client_dump_path, cluster_dump_path)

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




    if server.client_self_just_is_open:
        cluster_acc_record = server.cluster_acc_record_client_self_just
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
            draw_client(acc_lst=client_acc_record_wto_FT, experiment_path=global_config["experiment"], judge=False,
                        acc_lst_cluster=client_acc_record_cluster_no_FT,
                        acc_lst_self_just=client_acc_record_self_just_no_FT)

    if server.inference_is_open:
        draw_cluster(cluster_lst=server.cluster_acc_record, experiment_path=global_config["experiment"], judge=False)
    if server.client_self_just_is_open:
        draw_cluster(cluster_lst=server.cluster_acc_record_client_self_just, experiment_path=global_config["experiment"],
                     judge=False, cluster=False, self_just=True)




