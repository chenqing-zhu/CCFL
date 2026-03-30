import random
import torch
import numpy as np
from src.utils import Random
from torch.utils.data import TensorDataset
import math

import matplotlib.mlab as mlab
import matplotlib.pyplot as plt
from scipy.stats import norm, t

def test_data_amplify(lst, threshold):
    # lst: an integer list with 0, aims to amplify the non-zero integers smaller than threshold
    non_zeros = []
    for ele in lst:
        if ele > 0:
            non_zeros.append(ele)
    max_num = max(non_zeros)
    times = threshold//max_num
    non_zeros = [ele * times for ele in non_zeros]
    j = 0
    for i in range(len(lst)):
        if lst[i] != 0:
            lst[i] = non_zeros[j]
            j += 1
    return lst



def get_nearest_timestamp(timestamp, timestamp_lst):
    i = 0
    if timestamp <= timestamp_lst[i]: return i
    while i < len(timestamp_lst):
        if timestamp == timestamp_lst[i]: return i
        elif timestamp > timestamp_lst[i]: i+=1
        else:
            bigger = timestamp_lst[i]
            smaller = timestamp_lst[i-1]
            if bigger-timestamp <= timestamp-smaller: return i
            else: return i-1
    return i-1


def construct_dataset_via_shards(data_shards):
    """data_shards: a list of TensorDataset"""
    x_lst = []
    y_lst = []
    for shard in data_shards:
        try:
            for x, y in shard:
                x_lst.append(x.cpu().numpy())
                y_lst.append(y.cpu().numpy())
        except Exception:
            x_lst.append(shard[0].cpu().numpy())
            y_lst.append(shard[1].cpu().numpy())


    order = np.arange(len(x_lst))
    np.random.shuffle(order)
    x_lst = np.array(x_lst)[order]
    y_lst = np.array(y_lst)[order]

    tensor_x_lst = []
    tensor_y_lst = []
    for x in x_lst:
        tensor_x_lst.append(torch.tensor(x, dtype=torch.float))
    for y in y_lst:
        tensor_y_lst.append(torch.tensor(y, dtype=torch.float))

    train_data = torch.tensor(np.array([item.cpu().detach().numpy() for item in tensor_x_lst])).cuda()
    train_label = torch.tensor(np.array([item.cpu().detach().numpy() for item in tensor_y_lst])).cuda()

    dataset = TensorDataset(train_data, train_label)
    return dataset


def generate_stale_list(step, shuffle, n):
    stale_list = []
    for i in range(n[0]):
        stale_list.append(0)

    bound = 0
    for i in range(1, len(n)):
        for j in range(n[i]):
            while True:
                s = random.randint(bound, bound + step)
                if s != 0:
                    break # 生成一个不为0的
            stale_list.append(s)
        bound += step
    if shuffle:
        np.random.shuffle(stale_list)
    return stale_list


def get_stale_list(filename):
    stale_list = []
    with open(filename) as f:
        for line in f:
            stale_list.append(int(line))
    return stale_list


def generate_non_iid_data(x, y, label_lists, data_lists):
    client_datasets = []
    for i in range(len(label_lists)):
        index_list = []
        for j in range(len(label_lists[i])):
            ids = np.flatnonzero(y == label_lists[i][j])  # 返回值为label_lists[i][j]在y中的元素下标
            ids = np.random.choice(ids, data_lists[i][j], replace=False)
            index_list.append(ids)
        index_list = np.hstack(index_list)
        client_x = x[index_list]
        client_y = y[index_list]
        client_datasets.append(TensorDataset(client_x.clone().detach(), client_y.clone().detach()))
    return client_datasets


def generate_data_lists(max_size, min_size, num, label_lists):
    data_lists = []
    data_list = generate_data_list(max_size, min_size, num)
    for i in range(len(label_lists)):
        tmp_list = []
        # for j in range(len(label_lists[i]) - 1):
        #     tmp_list.append(data_list[i] // len(label_lists[i]))
        # tmp_list.append(data_list[i] - data_list[i] // len(label_lists[i]) * (len(label_lists[i]) - 1))
        upper_limit = data_list[i]
        for j in range(len(label_lists[i])-1):
            tmp_list.append(random.randint(1, upper_limit-1))
        divide = sum(tmp_list)/upper_limit
        for j in range(len(tmp_list)):
            tmp_list[j] = int(tmp_list[j] // divide)
            if tmp_list[j] < 1: tmp_list[j] = 1
        tmp_list.append(upper_limit-sum(tmp_list))
        data_lists.append(tmp_list)
    return data_lists


def generate_data_list(max_size, min_size, num):
    ans = []
    for _ in range(num):
        ans.append(random.randint(min_size, max_size))
    return ans


def generate_label_lists(label_num_list, left, right, shuffle=False):
    label_lists = []
    if shuffle:
        label_total = 0
        for label_num in label_num_list:
            label_total = label_total + label_num
        epoch = int(label_total // (right - left)) + 1
        label_all_list = []
        for i in range(epoch):
            label_all_list = label_all_list + Random.shuffle_random(left, right)
        pos = 0
        for label_num in label_num_list:
            label_lists.append(label_all_list[pos: pos + label_num])
            pos += label_num
    else:
        labels = range(left, right)
        for label_num in label_num_list:
            label_list = np.random.choice(labels, label_num, replace=False)
            label_lists.append(label_list)
    return label_lists


def generate_label_lists_by_step(step, num_list, left, right, shuffle=False):
    label_lists = []
    bound = 1
    if shuffle:
        label_total = 0
        label_all_lists = []
        for i in num_list:
            label_total += bound * i
            bound += step
        bound = 1
        epoch = int(label_total // (right - left)) + 1
        for i in range(epoch):
            label_all_lists += Random.shuffle_random(left, right)
        pos = 0
        for i in range(len(num_list)):
            for j in range(num_list[i]):
                label_lists.append(label_all_lists[pos : pos + bound])
                pos = pos + bound
            bound += step
    else:
        labels = range(left, right)
        for i in range(len(num_list)):
            for j in range(num_list[i]):
                s = np.random.choice(labels, bound, replace=False)
                label_lists.append(s.tolist())
            bound += step
    return label_lists


def get_order_as_tuple(filename):
    mylist = []
    with open(filename) as f:
        for line in f:
            mylist.append(int(line))
    return torch.tensor(mylist)


def saveOrder(filename, result):
    save = open("../results/" + filename, "w")
    for w in result:
        save.write(str(w.numpy()) + "\n")
    save.close()


def saveAns(filename, result):
    save = open(filename, "w")
    save.write(str(result))
    save.close()


def converge_to_one(rst):
    # rst: 0-1之间的，值越大代表重要性越大

    avg_rst = sum(rst) / len(rst)

    rst_copy = rst[::]
    rst.sort()
    max_rst = rst[-1]
    max_index = rst_copy.index(max_rst)
    second_max_rst = rst[-2]
    second_index = rst_copy.index(second_max_rst)

    lst = []
    for i in range(len(rst_copy)):
        if i == max_index or i == second_index:
            lst.append(rst_copy[i])
        else:
            if rst_copy[i] < avg_rst:
                rst_copy[i] = 0
            else:
                lst.append(rst_copy[i])

    a = [math.exp(lst[i] / (max(lst) - min(lst))) for i in range(len(lst))]
    sum_a = sum(a)
    lst = [a[i] / sum_a for i in range(len(a))]

    i = 0
    for j in range(len(rst_copy)):
        if rst_copy[j] == 0:
            continue
        else:
            rst_copy[j] = lst[i]
            i += 1

    return rst_copy

def softmax(lst: list, exem):
    a = [math.exp(lst[i]*exem) for i in range(len(lst))]
    sum_a = sum(a)
    lst = [a[i] / sum_a for i in range(len(a))]
    return lst

def softmax_cancel_0(lst:list):
    lst_2 = []
    for ele in lst:
        if ele != 0:
            lst_2.append(ele)
    a = [math.exp(lst_2[i] * 10) for i in range(len(lst_2))]
    sum_a = sum(a)
    lst_2 = [a[i] / sum_a for i in range(len(a))]
    i = 0
    j = 0
    while j<len(lst):
        if lst[j] == 0:
            j += 1
        else:
            lst[j] = lst_2[i]
            j += 1
            i += 1
    return lst

def compute_weights_difference(cluster_weights, client_weights):
    l2_norm = 0
    for key, var in cluster_weights.items():
        ele1 = var.clone().cpu().numpy()
        ele1 = ele1.flatten()
        ele2 = client_weights[key].cpu().numpy()
        ele2 = ele2.flatten()
        new = ele1 - ele2
        new = np.square(new)
        l2_norm = np.sum(new)
    l2_norm = math.sqrt(l2_norm)
    return l2_norm

def normal_dist(lst, client_rst, confidence_level):

    """
    used for cluster aggregation, if client's weights deviates too much from cluster's experience,
    the weights would not be used for aggregation.
    :param lst: cluster's weights lst
    :param weights: client's weights
    :param confidence_level:
    :return: Bool: whether the weights should be accepted
    """

    mean, std_dev = norm.fit(lst)  # 拟合数据
    # plt.hist(lst, density=True)  # 绘制直方图
    x = np.linspace(min(lst), max(lst), num=100)
    # pdf = norm.pdf(x, mean, std_dev)  # 计算概率密度函数
    # plt.plot(x, pdf)  # 绘制概率密度函数
    # plt.show()  # 显示绘制结果

    flag = "right"
    if confidence_level < 0:
        flag = "left"
        confidence_level = -confidence_level

    lower, upper = norm.interval(confidence_level, loc=mean, scale=std_dev)  # 计算置信区间
    # print(lower, upper)

    if flag == "right":
        threshold = upper
    else:
        threshold = lower

    if client_rst > threshold:
        print("upper bound: {0:.4f}, client_rst: {1:.4f}, False.".format(threshold, client_rst))
        info = "upper bound: {0:.4f}, client_rst: {1:.4f}, False. \n".format(threshold, client_rst)
        return False, info
    else:
        print("upper bound: {0:.4f}, client_rst: {1:.4f}, True.".format(threshold, client_rst))
        info = "upper bound: {0:.4f}, client_rst: {1:.4f}, True. \n".format(threshold, client_rst)
        return True, info

import psutil
def measure_memory_usage(func):
    process = psutil.Process()
    before_memory = process.memory_info().rss

    func()  # Execute the provided function

    after_memory = process.memory_info().rss
    memory_used = after_memory - before_memory
    return memory_used

def compute_weights(weights_list, aggregation_list):
    new_weights = {}
    for i in range(len(weights_list)):
        weights = weights_list[i]
        if i == 0:
            for key, var in weights.items():
                new_weights[key] = var.clone()
                if torch.cuda.is_available():
                    new_weights[key] = new_weights[key].cuda()
                    new_weights[key] = aggregation_list[0]*new_weights[key]
        else:
            for key, var in weights.items():
                aaa = var.clone()
                if torch.cuda.is_available():
                    aaa = aaa.cuda()
                    new_weights[key] = new_weights[key] + aggregation_list[i]*aaa
    return new_weights


if __name__ == '__main__':
    # lst = [0.05338287353515625,-2.0261454582214355,1.517552375793457,0.7000026702880859,1.9580140113830566,-0.10997223854064941,13.24696159362793,7.418928146362305,14.726239204406738,7.314154148101807,7.333271503448486,7.659468650817871,15.743430137634277,14.014500379562378,6.6306798458099365,15.623595476150513,10.829023838043213,15.219638109207153,14.730112791061401,11.874836921691895,15.146323442459106,8.040132761001587,7.911637783050537,11.52306866645813,6.427314519882202,12.105242490768433,16.380119800567627,12.073614597320557,7.466262578964233,14.561550378799438,10.416685342788696,7.77650785446167,12.63045048713684,9.296894550323486,11.051579236984253,6.398680686950684,6.627897500991821,6.639452934265137,6.303356647491455,5.621869802474976,15.203741073608398,7.088040113449097,5.502317190170288,5.9247095584869385,5.652377367019653,15.878787517547607,5.877222061157227,5.54185676574707,7.9084718227386475,12.9074125289917,5.326151609420776,7.470706462860107,4.643222093582153,10.518571138381958,9.422524690628052,12.543190240859985,5.58447790145874,14.33615779876709,8.19938349723816,5.972753524780273]
    # print(sum(lst)/len(lst))
    # normal_dist(lst, 14.561550378799438, 0)
    # normal_dist(lst, 14.561550378799438, -0.1)
    # normal_dist(lst, 14.561550378799438, 0.3)
    # normal_dist(lst, 14.561550378799438, 0.5)
    # normal_dist(lst, 14.561550378799438, 0.7)

    print(test_data_amplify([0, 1, 3, 1], 100))