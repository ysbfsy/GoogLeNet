from locale import normalize

import torch
import torch.utils.data as Data
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torchvision.datasets import FashionMNIST
from torchvision.datasets import ImageFolder

from model import GoogLeNet,Inception

from PIL import Image

def test_data_process():
    ROOT_TRAIN = r'data\test'

    normalize = transforms.Normalize(mean=[0.22890999,0.1963964,0.14335695],
                                     std=[0.09950233,0.07996743,0.06593084])
    # 定义数据集的处理方法
    test_transform = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), normalize])

    # 加载数据集
    test_data = ImageFolder(ROOT_TRAIN, transform=test_transform)

    test_dataloader = Data.DataLoader(dataset=test_data,
                                       batch_size=1,
                                       shuffle=True,
                                       num_workers=0)



    return test_dataloader

test_dataloader = test_data_process()
def test_model_process(model,test_dataloader):
    #定义设备：
    device = "cuda" if torch.cuda.is_available() else "cpu"
    #将模型放入设备中
    model = model.to(device)
    #初始化一些参数
    test_corrects = 0.0
    test_num = 0.0

    #模型推理：梯度置为0
    with torch.no_grad():
        for test_data_x,test_data_y in test_dataloader:

            test_data_x = test_data_x.to(device)
            test_data_y = test_data_y.to(device)
            #将模型设为评估模式
            model.eval()

            output = model(test_data_x)

            pre_lab = torch.argmax(output, dim=1)

            test_corrects += (pre_lab == test_data_y).sum()
            #将所有的测试样本进行累加
            test_num += test_data_x.size(0)

    test_acc = test_corrects.double().item() / test_num
    print("测试的准确率为：", test_acc)

if __name__ == '__main__':
    model = GoogLeNet(Inception)
    model.load_state_dict(torch.load('./best_model.pth'))
    # 加载测试数据
    test_dataloader = test_data_process()
    # 加载模型测试的函数
    test_model_process(model,test_dataloader)

    # # #设定测试所用设备
    # device = "cuda" if torch.cuda.is_available() else "cpu"
    # model = model.to(device)
    # #
    # classes = ['猫','狗']
    # #
    # # with torch.no_grad():
    # #     for b_x , b_y in test_dataloader:
    # #         b_x = b_x.to(device)
    # #         b_y = b_y.to(device)
    # #
    # #         #模型设为验证模式
    # #         model.eval()
    # #         output = model(b_x)
    # #         pre_lab = torch.argmax(output, dim=1)
    # #
    # #         result = pre_lab.item()
    # #
    # #         label = b_y.item()
    # #
    # #         print("预测值：",classes[result],"-------------","真实值",classes[label])
    #
    #
    # image  = Image.open('img_7.png')
    # # print(image.size) #(474, 592)
    # normalize = transforms.Normalize(mean=[0.16207108, 0.15101928, 0.13847153],std=[0.05800501, 0.05212834, 0.04776142])
    # test_transform = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), normalize])
    # image = test_transform(image)
    # #print(image.shape)#torch.Size([3, 224, 224])
    # #增加批次的维度    （添加一个批次为1的维度）因为实际上我们的每次输入都是带有batch 这个维度的
    # image = image.unsqueeze(0)
    # #print(image.shape)
    #
    # with torch.no_grad():
    #     model.eval()
    #
    #     image = image.to(device)
    #     output = model(image)
    #     pre_lab = torch.argmax(output, dim=1)
    #     result = pre_lab.item()
    #     print(classes[result])
    #
    #
    #
    #
    #
    #
    #
    #

