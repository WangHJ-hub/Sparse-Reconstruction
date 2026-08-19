import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
import time, copy
from residualattentionUnet20x20 import ResidualAttentionUNet


def batch_gradient_3d(field_batch):
    """
    批量计算三维场的一阶梯度分量 (gx, gy, gz)。

    差分规则（以 x 方向为例，dx=1）：
    - 非边界点: gx = (f[i+1] - f[i-1]) / 2
    - 左边界点: gx = (f[i+1] - f[i]) / 1
    - 右边界点: gx = (f[i] - f[i-1]) / 1

    输入: field_batch - (batch_size, depth, height, width)
    输出: gx, gy, gz，各为 (batch_size, depth, height, width)
    """
    field = field_batch.double()

    # x 方向梯度（沿 width，最后一维）
    gx = torch.zeros_like(field)
    gx[..., 1:-1] = (field[..., 2:] - field[..., :-2]) / 2.0
    gx[..., 0] = field[..., 1] - field[..., 0]
    gx[..., -1] = field[..., -1] - field[..., -2]

    # y 方向梯度（沿 height，中间维）
    gy = torch.zeros_like(field)
    gy[..., 1:-1, :] = (field[..., 2:, :] - field[..., :-2, :]) / 2.0
    gy[..., 0, :] = field[..., 1, :] - field[..., 0, :]
    gy[..., -1, :] = field[..., -1, :] - field[..., -2, :]

    # z 方向梯度（沿 depth，第一维）
    gz = torch.zeros_like(field)
    gz[:, 1:-1] = (field[:, 2:] - field[:, :-2]) / 2.0
    gz[:, 0] = field[:, 1] - field[:, 0]
    gz[:, -1] = field[:, -1] - field[:, -2]

    return gx.float(), gy.float(), gz.float()


def scale_data(seq):
    scale = np.max(seq, axis=0) - np.min(seq, axis=0)
    data_min = np.min(seq, axis=0)
    for i in range(len(seq[0])):
        if scale[i] < 1e-10:
            scale[i] = 1e-10
    data_scale = (seq - data_min) / scale
    return data_scale, scale, data_min


def load_and_prepare_data_3d(grid_size=(5, 20, 20)):
    depth, height, width = grid_size
    grid_points = depth * height * width

    # 加载数据 - 假设数据已经预处理为三维格式
    xvec_train = np.loadtxt(
        r"E:\Python\neural opreator\sparse reconstruction\稀疏重构3d\data20003d\press_train3D2(1time).txt")  # (1000,2000)
    xvec_test = np.loadtxt(
        r"E:\Python\neural opreator\sparse reconstruction\稀疏重构3d\data20003d\press_test3D2(1time).txt")  # (500,2000)
    yvec_train = np.loadtxt(
        r"E:\Python\neural opreator\sparse reconstruction\稀疏重构3d\data20003d\sw_train3D2(1time).txt")  # (1000,2000)
    yvec_test = np.loadtxt(
        r"E:\Python\neural opreator\sparse reconstruction\稀疏重构3d\data20003d\sw_test3D2(1time).txt")  # (500,2000)
    nreal = 500
    ntest = 100

    xvec_train = xvec_train[:nreal]
    xvec_test = xvec_test[:ntest]
    yvec_train = yvec_train[:nreal]
    yvec_test = yvec_test[:ntest]

    # 预处理
    # xvec_train, scale_1, min_1 = scale_data(xvec_train)
    # yvec_train, scale_2, min_2 = scale_data(yvec_train)
    # xvec_test = (xvec_test - min_1) / scale_1
    # yvec_test = (yvec_test - min_2) / scale_2

    # 重塑为3D形状 [batch, 1, depth, height, width]
    xtensor_train = torch.tensor(xvec_train, dtype=torch.float32).cuda().view(nreal, depth, height, width)
    ytensor_train = torch.tensor(yvec_train, dtype=torch.float32).cuda().view(nreal, depth, height, width)
    xtensor_test = torch.tensor(xvec_test, dtype=torch.float32).cuda().view(ntest, depth, height, width)
    ytensor_test = torch.tensor(yvec_test, dtype=torch.float32).cuda().view(ntest, depth, height, width)

    # 在GPU上计算三个方向的一阶梯度分量（标签，基于未归一化场）
    with torch.no_grad():
        gx_sw_train, gy_sw_train, gz_sw_train = batch_gradient_3d(ytensor_train)
        gx_sw_test, gy_sw_test, gz_sw_test = batch_gradient_3d(ytensor_test)

        gx_sw_train_flat = gx_sw_train.reshape(nreal, grid_points)
        gy_sw_train_flat = gy_sw_train.reshape(nreal, grid_points)
        gz_sw_train_flat = gz_sw_train.reshape(nreal, grid_points)
        gx_sw_test_flat = gx_sw_test.reshape(ntest, grid_points)
        gy_sw_test_flat = gy_sw_test.reshape(ntest, grid_points)
        gz_sw_test_flat = gz_sw_test.reshape(ntest, grid_points)

        # 全部样本、全部网格点 原场/梯度模长 之比的全局均值，作为标量权重
        eps = 1e-10
        grad_mag_train = gx_sw_train.abs() + gy_sw_train.abs() + gz_sw_train.abs()
        grad_loss_weight = (ytensor_train / (grad_mag_train + eps)).mean().item()

    # 预处理
    xvec_train, scale_1, min_1 = scale_data(xvec_train)
    yvec_train, scale_2, min_2 = scale_data(yvec_train)
    xvec_test = (xvec_test - min_1) / scale_1
    yvec_test = (yvec_test - min_2) / scale_2

    xtensor_train = torch.tensor(xvec_train, dtype=torch.float32).cuda().view(nreal, depth, height, width)
    ytensor_train = torch.tensor(yvec_train, dtype=torch.float32).cuda().view(nreal, depth, height, width)
    xtensor_test = torch.tensor(xvec_test, dtype=torch.float32).cuda().view(ntest, depth, height, width)
    ytensor_test = torch.tensor(yvec_test, dtype=torch.float32).cuda().view(ntest, depth, height, width)

    # 各方向梯度分别归一化
    gx_sw_train_flat, scale_gx, min_gx = scale_data(gx_sw_train_flat.detach().cpu().numpy())
    gy_sw_train_flat, scale_gy, min_gy = scale_data(gy_sw_train_flat.detach().cpu().numpy())
    gz_sw_train_flat, scale_gz, min_gz = scale_data(gz_sw_train_flat.detach().cpu().numpy())
    gx_sw_test_flat = (gx_sw_test_flat.detach().cpu().numpy() - min_gx) / scale_gx
    gy_sw_test_flat = (gy_sw_test_flat.detach().cpu().numpy() - min_gy) / scale_gy
    gz_sw_test_flat = (gz_sw_test_flat.detach().cpu().numpy() - min_gz) / scale_gz

    # 创建归一化参数的GPU张量
    scale_sw_tensor = torch.tensor(scale_2, dtype=torch.float32).cuda().view(1, depth, height, width)
    min_sw_tensor = torch.tensor(min_2, dtype=torch.float32).cuda().view(1, depth, height, width)
    scale_gx_tensor = torch.tensor(scale_gx, dtype=torch.float32).cuda().view(1, depth, height, width)
    min_gx_tensor = torch.tensor(min_gx, dtype=torch.float32).cuda().view(1, depth, height, width)
    scale_gy_tensor = torch.tensor(scale_gy, dtype=torch.float32).cuda().view(1, depth, height, width)
    min_gy_tensor = torch.tensor(min_gy, dtype=torch.float32).cuda().view(1, depth, height, width)
    scale_gz_tensor = torch.tensor(scale_gz, dtype=torch.float32).cuda().view(1, depth, height, width)
    min_gz_tensor = torch.tensor(min_gz, dtype=torch.float32).cuda().view(1, depth, height, width)

    # 创建标签张量 (恢复3D形状)
    gx_sw_train_tensor = torch.tensor(gx_sw_train_flat, dtype=torch.float32).cuda().view(nreal, depth, height, width)
    gy_sw_train_tensor = torch.tensor(gy_sw_train_flat, dtype=torch.float32).cuda().view(nreal, depth, height, width)
    gz_sw_train_tensor = torch.tensor(gz_sw_train_flat, dtype=torch.float32).cuda().view(nreal, depth, height, width)
    gx_sw_test_tensor = torch.tensor(gx_sw_test_flat, dtype=torch.float32).cuda().view(ntest, depth, height, width)
    gy_sw_test_tensor = torch.tensor(gy_sw_test_flat, dtype=torch.float32).cuda().view(ntest, depth, height, width)
    gz_sw_test_tensor = torch.tensor(gz_sw_test_flat, dtype=torch.float32).cuda().view(ntest, depth, height, width)

    return (xtensor_train, ytensor_train, xtensor_test, ytensor_test,
            scale_sw_tensor, min_sw_tensor,
            scale_gx_tensor, min_gx_tensor,
            scale_gy_tensor, min_gy_tensor,
            scale_gz_tensor, min_gz_tensor,
            gx_sw_train_tensor, gy_sw_train_tensor, gz_sw_train_tensor,
            gx_sw_test_tensor, gy_sw_test_tensor, gz_sw_test_tensor,
            grad_loss_weight,
            batch_gradient_3d)


def main_3d():
    # 设置三维网格尺寸
    grid_size = (5, 20, 20)  # 深度, 高度, 宽度

    # 加载和准备三维数据
    (inputtensor, label1, inputtensor2, label2,
     scale_sw_tensor, min_sw_tensor,
     scale_gx_tensor, min_gx_tensor,
     scale_gy_tensor, min_gy_tensor,
     scale_gz_tensor, min_gz_tensor,
     gx_sw_train_tensor, gy_sw_train_tensor, gz_sw_train_tensor,
     gx_sw_test_tensor, gy_sw_test_tensor, gz_sw_test_tensor,
     grad_loss_weight,
     batch_gradient_3d) = load_and_prepare_data_3d(grid_size)

    nreal = 500
    ntest = 100
    print(f'Adaptive gradient loss weight (mean field/grad ratio): {grad_loss_weight:.6f}')

    # 初始化三维模型
    model = ResidualAttentionUNet(in_channels=5, out_channels=5).cuda()

    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()
    scaler = GradScaler()  # 混合精度训练

    # 训练参数
    num_epochs = 1000
    lowestloss1 = float('inf')

    # 记录文件
    f = open(f'allloss{nreal}-train-3d-raugnet-press2sw.txt', 'w')
    f2 = open(f'allloss{ntest}-test-3d-raugnet-press2sw.txt', 'w')
    best_model_wts = copy.deepcopy(model.state_dict())

    starttime = time.time()

    for epoch in range(num_epochs):
        # 混合精度训练
        with autocast():
            # 前向传播 (3D)
            outputs = model(inputtensor)

            # 反归一化计算原始值
            outputs_original = outputs * scale_sw_tensor + min_sw_tensor

            # 在GPU上计算三个方向的一阶梯度分量 (3D)
            gx_outputs, gy_outputs, gz_outputs = batch_gradient_3d(outputs_original)

            # 各方向梯度分别归一化
            gx_outputs_normalized = (gx_outputs - min_gx_tensor) / scale_gx_tensor
            gy_outputs_normalized = (gy_outputs - min_gy_tensor) / scale_gy_tensor
            gz_outputs_normalized = (gz_outputs - min_gz_tensor) / scale_gz_tensor

            # Sobolev 训练：各方向梯度分别做 MSE，再相加
            loss_press = criterion(outputs, label1)
            loss_gradient = (criterion(gx_outputs_normalized, gx_sw_train_tensor)
                             + criterion(gy_outputs_normalized, gy_sw_train_tensor)
                             + criterion(gz_outputs_normalized, gz_sw_train_tensor))
            loss = loss_press + loss_gradient / grad_loss_weight

        # 反向传播
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        # 记录训练损失
        f.write(f"{loss_press.item():e}\n")

        # 测试集评估
        with torch.no_grad():
            outputs2 = model(inputtensor2)
            loss_press2 = criterion(outputs2, label2)
            f2.write(f"{loss_press2.item():e}\n")

            # 保存最佳模型
            if loss_press2 < lowestloss1:
                lowestloss1 = loss_press2
                best_model_wts = copy.deepcopy(model.state_dict())

        # 每10个epoch打印一次
        if epoch % 10 == 0:
            print(f"Epoch {epoch}: Train Loss={loss_press.item():.6f}, "
                  f"Grad Loss={loss_gradient.item():.6f}, Test Loss={loss_press2.item():.6f}")

    endtime = time.time()
    print(f'Training completed in {endtime - starttime:.2f} seconds')
    lowest_test = lowestloss1.item() if torch.is_tensor(lowestloss1) else lowestloss1
    print(f'Lowest Test Loss: {lowest_test:.6f}')

    # 保存最佳模型
    model.load_state_dict(best_model_wts)
    torch.save(model, f'NNmodel-3d-raugnet-press2sw-{nreal}epochs.pkl')

    f.close()
    f2.close()


if __name__ == "__main__":
    main_3d()