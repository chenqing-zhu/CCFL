import copy
import torch
import torch.nn as nn

def train_one_epoch(epoch, dev, train_dl, loss_func, opti, mu, batch_size, local_model, global_model, training_acc_bar, accuracy_times_bar):
    accuracy_times = 0
    # 设置迭代次数
    data_sum = 0
    m = ""
    for e in range(epoch):
        test_correct = 0
        for batch_index, (data, label) in enumerate(train_dl):
            data, label = data.float(), label.float()
            data, label = data.to(dev), label.to(dev)
            # 模型上传入数据
            preds = local_model(data)
            # 计算损失函数
            loss = loss_func(preds, label.long())
            data_sum += label.size(0)
            # 正则项
            if mu != 0:
                proximal_term = 0.0
                for w, w_t in zip(local_model.parameters(), global_model.get_parameters()):
                    proximal_term += (w - w_t).norm(2)
                loss = loss + (mu / 2) * proximal_term
            # 反向传播
            loss.backward()
            # 计算梯度，并更新梯度
            opti.step()
            # 将梯度归零，初始化梯度
            opti.zero_grad()
            # 返回当前Client基于自己的数据训练得到的新的模型参数
            _, id = torch.max(preds.data, 1)
            this_batch_acc = torch.sum(id == label.data).cpu().numpy()
            # print("epoch {0} batch {1} accuracy {2:.4f}".format(e, batch_index, this_batch_acc/batch_size))
            test_correct += this_batch_acc
        accuracy = test_correct / (len(train_dl) * batch_size)
        if e==0 or (e+1)%5 == 0:
            print("epoch:" + str(e) + ", acc:" + str(accuracy))
            m = m + "epoch:" + str(e) + ", acc:" + str(accuracy) + "\n"
        if accuracy > training_acc_bar:
            accuracy_times += 1
            if accuracy_times >= accuracy_times_bar:
                print("Accuracy bar arrives; epoch:" + str(e) + ", acc:" + str(accuracy))
                m += "Accuracy bar arrives; epoch:" + str(e) + ", acc:" + str(accuracy) + "\n"
                break
    weights = copy.deepcopy(local_model.state_dict())
    for k, v in weights.items():
        weights[k] = weights[k].cpu().detach()
    return data_sum, weights, m


def validation_epoch(model, test_dl):
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    # Only 1 batch
    for data, label in test_dl:
        data, label = data.to(dev), label.to(dev)
        outputs = model(data)
        _, id = torch.max(outputs.data, 1)
        rst = id.tolist()
        return rst


def test_accuracy(model, test_dl, batch_size):
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    test_correct = 0
    total = 0
    for batch_index, (data, label) in enumerate(test_dl):
        data, label = data.float(), label.float()
        data, label = data.to(dev), label.to(dev)
        outputs = model(data)
        _, id = torch.max(outputs.data, 1)
        total += outputs.shape[0]
        test_correct += torch.sum(id == label.data).cpu().numpy()
    accuracy = test_correct / total
    print(test_correct, total)
    return accuracy


def test_loss_and_accuracy(model, loss_func, test_dl, batch_size):
    test_correct = 0
    loss = 0
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    for batch_index, (data, label) in enumerate(test_dl):
        data, label = data.to(dev), label.to(dev)
        outputs = model(data)
        _, id = torch.max(outputs.data, 1)
        loss += loss_func(outputs, label.long()).detach().cpu().numpy()
        test_correct += torch.sum(id == label.data).cpu().numpy()
    accuracy = test_correct / (len(test_dl) * batch_size)
    return loss, accuracy

def get_model_output(model, test_dl):
    output = []
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    for batch_index, (data, label) in enumerate(test_dl):
        data, label = data.to(dev), label.to(dev)
        outputs = model(data)
        _, id = torch.max(outputs.data, 1)
        output.extend(list(id))
    return output

def test_all(model, loss_func, test_dl):
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    test_correct = 0
    loss = 0
    output = []
    total = 0
    for batch_index, (data, label) in enumerate(test_dl):
        data, label = data.float(), label.float()
        data, label = data.to(dev), label.to(dev)
        outputs = model(data)
        _, id = torch.max(outputs.data, 1)
        total += outputs.shape[0]
        loss += loss_func(outputs, label.long()).detach().cpu().numpy()
        test_correct += torch.sum(id == label.data).cpu().numpy()
        output.extend(id.tolist())
    accuracy = test_correct / total
    return accuracy, loss, output

def get_teacher_outputs(model, test_dl):
    rst= []
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    for batch_index, (data, label) in enumerate(test_dl):
        data, label = data.to(dev), label.to(dev)
        outputs = model(data)
        rst.append(outputs)
    return rst


# Define the training loop
def train_student(epoch, model, dev, train_dl, optimizer, criterion, temperature, alpha, teacher_outputs):
    model.train()
    teacher_output_list = teacher_outputs
    info = ""
    for e in range(epoch):
        for batch_index, (data, label) in enumerate(train_dl):
            data, label = data.float(), label.float()
            data, label = data.to(dev), label.to(dev)

            optimizer.zero_grad()

            # Forward pass
            outputs = model(data)

            # Generate soft targets from teacher model
            with torch.no_grad():
                soft_targets = nn.functional.softmax(teacher_output_list[batch_index] / temperature, dim=1)

            # Compute the knowledge distillation loss
            loss_kd = nn.KLDivLoss()(nn.functional.log_softmax(outputs / temperature, dim=1), soft_targets) * temperature * temperature * alpha

            # Compute the standard cross-entropy loss
            loss_ce = criterion(outputs, label.long())

            if (e % 5 == 0) and (batch_index % 5 == 0):
                print("Epoch {0}, batch {1}, loss_kd: {2:4f}, loss_ce: {3:.4f}".format(e, batch_index, loss_kd, loss_ce))
                info += "Epoch {0}, batch {1}, loss_kd: {2:4f}, loss_ce: {3:.4f}\n".format(e, batch_index, loss_kd, loss_ce)

            # Combine the two losses
            loss = loss_kd + loss_ce

            # Backward pass and optimization
            loss.backward()
            optimizer.step()

    weights = copy.deepcopy(model.state_dict())
    for k, v in weights.items():
        weights[k] = weights[k].cpu().detach()

    return weights, info

def train_one_epoch_self_just(epoch, dev, train_dl, loss_func, opti, mu, batch_size, local_model, global_model_list, training_acc_bar, accuracy_times_bar, global_model_aggregation_list):
    accuracy_times = 0
    # 设置迭代次数
    data_sum = 0
    m = ""
    copy_model = copy.deepcopy(local_model)
    for e in range(epoch):
        test_correct = 0
        for batch_index, (data, label) in enumerate(train_dl):
            data, label = data.float(), label.float()
            data, label = data.to(dev), label.to(dev)
            # 模型上传入数据
            preds = local_model(data)
            # 计算损失函数
            loss = loss_func(preds, label.long())
            data_sum += label.size(0)
            # 正则项
            if mu != 0:
                proximal_term = 0.0
                for global_model, aggregation_alpha in zip(global_model_list, global_model_aggregation_list):
                    copy_model.load_state_dict(global_model)
                    for w, w_t in zip(local_model.parameters(), copy_model.parameters()):
                        proximal_term += aggregation_alpha*(w - w_t).norm(2)
                loss = loss + (mu / 2) * proximal_term
            # 反向传播
            loss.backward()
            # 计算梯度，并更新梯度
            opti.step()
            # 将梯度归零，初始化梯度
            opti.zero_grad()
            # 返回当前Client基于自己的数据训练得到的新的模型参数
            _, id = torch.max(preds.data, 1)
            this_batch_acc = torch.sum(id == label.data).cpu().numpy()
            # print("epoch {0} batch {1} accuracy {2:.4f}".format(e, batch_index, this_batch_acc/batch_size))
            test_correct += this_batch_acc
        accuracy = test_correct / (len(train_dl) * batch_size)
        if e==0 or (e+1)%5 == 0:
            print("epoch:" + str(e) + ", acc:" + str(accuracy))
            m = m + "epoch:" + str(e) + ", acc:" + str(accuracy) + "\n"
        if accuracy > training_acc_bar:
            accuracy_times += 1
            if accuracy_times >= accuracy_times_bar:
                print("Accuracy bar arrives; epoch:" + str(e) + ", acc:" + str(accuracy))
                m += "Accuracy bar arrives; epoch:" + str(e) + ", acc:" + str(accuracy) + "\n"
                break
    weights = copy.deepcopy(local_model.state_dict())
    for k, v in weights.items():
        weights[k] = weights[k].cpu().detach()
    del copy_model
    return data_sum, weights, m

def test_percentage(model, loss_func, test_dl):
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    loss = []
    for batch_index, (data, label) in enumerate(test_dl):
        data, label = data.float(), label.float()
        data, label = data.to(dev), label.to(dev)
        outputs = model(data)
        _, id = torch.max(outputs.data, 1)
        loss.append(loss_func(outputs, label.long()).detach().cpu().numpy())
    return loss