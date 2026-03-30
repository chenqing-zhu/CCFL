This is the official guidance to use Client-Centric Federated Learning.

## python environment
The experiment is conducted under python3.8. Follow below command to build a new python environment:
```shell
conda create -n CCFL python=3.10
conda activate CCFL
pip install -r requirements.txt
```

## dataset preparation

The used data for all experiments are available at: link: https://pan.baidu.com/s/14Z6MwKi4V1TlrsbHF9RA-Q  password: l6ow

Please download the data and unzip it, and put them into below structure:
* CCPD_numbers -> ./src/dataset/CCPD/CCPD_numbers
* MiniImagenet_images -> ./src/dataset/MiniImagenet/MiniImagenet_images
* SVHN/train_32x32.mat -> ./src/dataset/MiniImagenet/train_32x32.mat
* SVHN/test_32x32.mat -> ./src/dataset/MiniImagenet/test_32x32.mat
* usps -> ./src/dataset/MiniImagenet/usps


## Initialization
To initialize all the datasets, just run all the `cv2rotate` file in folder `src/dataset`.
```shell
python src/dataset/CIFAR100-rotate/cifar100-cv2rotate.py
python src/dataset/CIFAR100-rotate/cifar100-cv2rotate-45degree.py
python src/dataset/CIFAR100-rotate/cifar100-cv2rotate-60degree.py
python src/dataset/FashionMNIST-rotate/FashionMNIST-cv2rotate.py
python src/dataset/FashionMNIST-rotate/FashionMNIST-cv2rotate-45degree.py
python src/dataset/FashionMNIST-rotate/FashionMNIST-cv2rotate-60degree.py
python src/dataset/MiniImagenet/MiniImagenet-rotate.py
python src/dataset/MiniImagenet/MiniImagenet-rotate-45degree.py
python src/dataset/MiniImagenet/MiniImagenet-rotate-60degree.py
python src/dataset/USPS/usps_new.py
python src/dataset/MNIST+USPS/mnist+usps.py
python src/dataset/SVHN/svhn.py
python src/dataset/CCPD/ccpd.py
```

After initialization, run following commands to start FL project: `python main.py --config_path path\to\config --os_setting gpu_id`
* Examples:
`cd src/fl; python main.py --config_path config/cifar100/cifar100-4cluster.json --os_setting 0`

To run FashionMNIST / CIFAR100 / MIniImagenet Experiment, enter `src/fl`; To run Digit Recognition Experiment, enter `src/DigitRecognition`; 

## Config File
* validation:
  * validation_alpha1: $c_1$,
  * validation_alpha2: $c_2$ 
  * softmax_para: [7, 7] means to do softmax 2 times using the amplifier 7
* experiment: the directory ro save experiment results. They are stored at `src\results`. You can either specify the experiment path in the python command with `--experiment_path path\to\store\experiments`

* cluster_aggregation:
  * Cluster: **default, using this setting is OK** do aggregation by $d_k$ along with staleness control
* policy
  * policy is a list of options to choose when running the framework.
  * inference: do the CCFL training
  * client_contrast: run the local contrast experiment
  * self_just: run the FedSoft-Async experiment
  * big_client: used to run a big number of clients. _recommend to add this feature to avoid memory errors._
  * cluster_build: sometimes it is needed to use the same initialized cluster models. This command build initialized models and would memorize them.
  * cluster_same: use the initialized clusters built by `cluster_build`
    * when use `cluster_build` / `cluster_same` setting, you need to run the project with `python main.py ... --sequence_file_path FMNIST-4cluster`
      * `FMNIST-4cluster` is the storage path of initialized cluster models. Up to now only command for `FMNIST-4cluster` and `CIFAR100-4cluster` is supported. If you want to add other storage dirs, change it in `main.py`.
    * run the `build` command first 
  * an example setting: `["inference", "self_just", "client_contrast", "big_client"]`
    * runs `CCFL`, `FedSoft-Async`, `local` in a big client model
* server:
  * updating_policy
    * average: Use average policy
      * policy_para = 0
    * counts: Use first "policy_para"s clusters for updating
      * policy_para: no. of expected updated clusters
    * loss-base: define a score for updating
      * policy_para: score
  * adjustment_confidence_level
    * It is a list consisting of 3 floats, represents the confidence level of cluster_client_loss_difference_rst, cluster_client_loss_rst, cluster_client_weights_difference_rst
    * If the float > -1 and < 1, represents that this metric should be fulfilled.
    * example: `[0.7, 0.7, 0.7]` represents cluster_client_loss_difference_rst, cluster_client_loss_rst, cluster_client_weights_difference_rst should all in the confidence range of upper bound of 0.7
    * example: `[-0.7, -0.7, -0.7]` represents cluster_client_loss_difference_rst, cluster_client_loss_rst, cluster_client_weights_difference_rst should all in the confidence range of lower bound of 0.7
* cluster
  * `"training_acc_bar"`, `"accuracy_times_bar"`, `"epochs"` could be either `int/float` or `list`
    * `int/float`: all the cluster share the same protocol
    * `list`: each cluster has own protocol
* client
  * Just keep the current layout in config file