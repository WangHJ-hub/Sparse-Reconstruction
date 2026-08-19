import torch
import torch.nn as nn
import numpy as np
import math, copy, time
from residualattentionUnet20x20 import ResidualAttentionUNet
from residualattentionUnet20x20 import ResidualBlock
from residualattentionUnet20x20 import AttentionBlock


press_all = np.loadtxt(r"E:\Python\neural opreator\sparse reconstruction\稀疏重构3d\data20003d\press_test3D2(1time).txt")  # (1000,2000)
sw_all = np.loadtxt(r"E:\Python\neural opreator\sparse reconstruction\稀疏重构3d\data20003d\sw_test3D2(1time).txt")  # (1000,2000)
press_ = np.loadtxt(r"E:\Python\neural opreator\sparse reconstruction\稀疏重构3d\data20003d\press_train3D2(1time).txt")  # (1000,2000)
sw_ = np.loadtxt(r"E:\Python\neural opreator\sparse reconstruction\稀疏重构3d\data20003d\sw_train3D2(1time).txt")  # (1000,2000)

# parameter
ncell = 20*20*5
ntrain = 500
ntest = 100
height = 5
length = 20

name1 = f'NNmodel-3d-raugnet-press2sw-500epochs.pkl'
model1 = torch.load(name1)
model1.eval()
name2 = f'NNmodel-3d-raugnet-sw2press-500epochs.pkl'
model2 = torch.load(name2)
model2.eval()

press_all = press_all[:ntest]
sw_all = sw_all[:ntest]

# Normalize using train data statistics
scale_p = np.max(press_, axis=0)-np.min(press_, axis=0)
min_p = np.min(press_, axis=0)
for i in range(len(press_[0])):
    if scale_p[i] < 1e-10:
        scale_p[i] = press_[0]
scale_sw = np.max(sw_, axis=0)-np.min(sw_, axis=0)
min_sw = np.min(sw_, axis=0)
for i in range(len(sw_[0])):
    if scale_sw[i] < 1e-10:
        scale_sw[i] = sw_[0]


class NN(nn.Module):
    def __init__(self):
        super().__init__()
        self.rau_press = ResidualAttentionUNet(in_channels=5, out_channels=5)
        self.rau_sw = ResidualAttentionUNet(in_channels=5, out_channels=5)

    def forward(self, seq1, seq2):

        press_new = self.rau_press(seq1)

        sw_new = self.rau_sw(seq2)

        return sw_new, press_new


loss_MSE = torch.nn.MSELoss(reduction='mean')
rand_array = torch.tensor([(0+400*i, 19+400*i, 189+400*i, 190+400*i, 380+400*i, 399+400*i) for i in range(0, 5)]).view(30)
learning_rate = 0.001
num_epochs = 60
noise_std = 0.01  # 稀疏硬点白噪声标准差（归一化空间）

mse_loss_all = np.zeros(ntest)
mse_press_all = np.zeros(ntest)
mse_sw_all = np.zeros(ntest)
relative_press_all = np.zeros(ntest)
relative_sw_all = np.zeros(ntest)
press_reconstruct_all = np.zeros((ntest, ncell))
sw_reconstruct_all = np.zeros((ntest, ncell))

starttime = time.time()

for sample_idx in range(ntest):
    print(f'Processing sample {sample_idx + 1}/{ntest}')

    press_original = press_all[sample_idx]
    sw_original = sw_all[sample_idx]

    press_train = (press_original - min_p) / scale_p
    press_train = press_train.reshape((1, ncell))
    press_train = torch.tensor(press_train).cuda().to(torch.float32)

    sw_train = (sw_original - min_sw) / scale_sw
    sw_train = sw_train.reshape((1, ncell))
    sw_train = torch.tensor(sw_train).cuda().to(torch.float32)

    press_sparse_noisy = press_train[0, rand_array] + torch.randn(30, device='cuda', dtype=torch.float32) * noise_std
    sw_sparse_noisy = sw_train[0, rand_array] + torch.randn(30, device='cuda', dtype=torch.float32) * noise_std

    press_train_src_sparse = press_sparse_noisy.unsqueeze(0)
    sw_train_src_sparse = sw_sparse_noisy.unsqueeze(0)

    model = NN().cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    inputtensor1 = torch.zeros(1, ncell).cuda()
    inputtensor2 = torch.zeros(1, ncell).cuda()

    for idx, number in enumerate(rand_array):
        inputtensor1[0, number] = press_sparse_noisy[idx]
    for idx, number in enumerate(rand_array):
        inputtensor2[0, number] = sw_sparse_noisy[idx]

    inputtensor1 = inputtensor1.reshape(1, height, length, length)
    inputtensor2 = inputtensor2.reshape(1, height, length, length)

    for epoch in range(num_epochs):
        sw0, press0 = model(inputtensor1, inputtensor2)
        sw1 = model1(press0.detach())
        press1 = model2(sw0.detach())

        press0_sparse = press0.reshape(1, ncell)[:, rand_array]
        sw0_sparse = sw0.reshape(1, ncell)[:, rand_array]
        loss1 = loss_MSE(sw0, sw1) + loss_MSE(press0, press1)
        loss2 = loss_MSE(press0_sparse, press_train_src_sparse) + loss_MSE(sw0_sparse, sw_train_src_sparse)
        loss = 0.5*loss1 + 0.5*loss2
        loss_test = 0.5 * loss_MSE(sw0.reshape(1, ncell), sw_train) + 0.5 * loss_MSE(press0.reshape(1, ncell), press_train)
        if epoch % 10 == 0:
            print(f"  Epoch {epoch}, Train_Loss_data: {loss:.4f}, Real_loss: {loss_test:.4f}")

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

    press_error = (press0.reshape(1, ncell) - press_train).detach().cpu().numpy()
    sw_error = (sw0.reshape(1, ncell) - sw_train).detach().cpu().numpy()
    mse_press_all[sample_idx] = np.mean(abs(press_error)**2, axis=1)[0]
    mse_sw_all[sample_idx] = np.mean(abs(sw_error)**2, axis=1)[0]
    mse_loss_all[sample_idx] = 0.5 * mse_press_all[sample_idx] + 0.5 * mse_sw_all[sample_idx]

    sw_reconstruct = sw0.reshape(1, ncell).detach().cpu().numpy() * scale_sw + min_sw
    press_reconstruct = press0.reshape(1, ncell).detach().cpu().numpy() * scale_p + min_p
    press_reconstruct_all[sample_idx] = press_reconstruct[0]
    sw_reconstruct_all[sample_idx] = sw_reconstruct[0]
    relative_press_all[sample_idx] = np.mean(abs(press_reconstruct - press_original) / press_original, axis=1)[0]
    relative_sw_all[sample_idx] = np.mean(abs(sw_reconstruct - sw_original) / sw_original, axis=1)[0]

    print(f"  Sample {sample_idx + 1} MSE: {mse_loss_all[sample_idx]:.6f}, "
          f"Relative press: {relative_press_all[sample_idx]:.6f}, "
          f"Relative sw: {relative_sw_all[sample_idx]:.6f}")

endtime = time.time()
print('Total time cost: ', endtime - starttime)
print(f'Mean MSE: {np.mean(mse_loss_all):.6f}')
print(f'Mean relative press error: {np.mean(relative_press_all):.6f}')
print(f'Mean relative sw error: {np.mean(relative_sw_all):.6f}')

np.savetxt('3d-parallel-PCFFR-raugnet-online-loss-noise.txt', mse_loss_all, delimiter=',', fmt='%.6f')
np.savetxt('3d-parallel-PCFFR-raugnet-online-press_loss-noise.txt', mse_press_all, delimiter=',', fmt='%.6f')
np.savetxt('3d-parallel-PCFFR-raugnet-online-sw_loss-noise.txt', mse_sw_all, delimiter=',', fmt='%.6f')
np.savetxt('3d-parallel-PCFFR-raugnet-online-relative-press-noise.txt', relative_press_all, delimiter=',', fmt='%.6f')
np.savetxt('3d-parallel-PCFFR-raugnet-online-relative-sw-noise.txt', relative_sw_all, delimiter=',', fmt='%.6f')
np.savetxt('3d-parallel-PCFFR-raugnet-online-press_reconstruct-noise.txt', press_reconstruct_all, delimiter=',', fmt='%.6f')
np.savetxt('3d-parallel-PCFFR-raugnet-online-sw_reconstruct-noise.txt', sw_reconstruct_all, delimiter=',', fmt='%.6f')
