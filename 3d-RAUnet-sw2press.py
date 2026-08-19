import torch
import torch.nn as nn
import torch.utils.data
import numpy as np
import copy
import time
import torch.nn.functional as F

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1),
            nn.BatchNorm2d(out_channels)
        ) if in_channels != out_channels else None

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out

class MultiHeadAttention(nn.Module):
    ''' Multi-Head Attention module '''

    def __init__(self, n_head, d_model, d_k, d_v, dropout=0.1):
        super().__init__()

        self.n_head = n_head
        self.d_k = d_k
        self.d_v = d_v
        # 三个线性层做矩阵乘法生成q, k, v.
        self.w_qs = nn.Linear(d_model, n_head * d_k, bias=False)
        self.w_ks = nn.Linear(d_model, n_head * d_k, bias=False)
        self.w_vs = nn.Linear(d_model, n_head * d_v, bias=False)
        self.fc = nn.Linear(n_head * d_v, d_model, bias=False)
        # ScaledDotProductAttention见下方
        self.attention = ScaledDotProductAttention(temperature=d_k ** 0.5)

        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_model, eps=1e-6)


    def forward(self, q, k, v, mask=None):
        d_k, d_v, n_head = self.d_k, self.d_v, self.n_head
        sz_b, len_q, len_k, len_v = q.size(0), q.size(1), k.size(1), v.size(1)
        residual = q
        # Pass through the pre-attention projection: b x lq x (n*dv)
        # b: batch_size, lq: translation task的seq长度, n: head数, dv: embedding vector length
        # Separate different heads: b x lq x n x dv.
        q = self.w_qs(q).view(sz_b, len_q, n_head, d_k) # project & reshape
        k = self.w_ks(k).view(sz_b, len_k, n_head, d_k)
        v = self.w_vs(v).view(sz_b, len_v, n_head, d_v)
        # Transpose for attention dot product: b x n x lq x dv
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        if mask is not None:
            mask = mask.unsqueeze(1)   # For head axis broadcasting.
            # (batchSize, 1, seqLen) -> (batchSize, 1, 1, seqLen)
        q, attn = self.attention(q, k, v, mask=mask)
        # Transpose to move the head dimension back: b x lq x n x dv
        # Combine the last two dimensions to concatenate all the heads together: b x lq x (n*dv)
        # view只能用在contiguous的variable上
        q = q.transpose(1, 2).contiguous().view(sz_b, len_q, -1)
        q = self.dropout(self.fc(q))
        # add & norm
        q += residual
        q = self.layer_norm(q)
        return q, attn


class ScaledDotProductAttention(nn.Module):
    ''' Scaled Dot-Product Attention '''

    def __init__(self, temperature, attn_dropout=0.1):
        super().__init__()
        self.temperature = temperature
        self.dropout = nn.Dropout(attn_dropout)

    def forward(self, q, k, v, mask=None):
        # q x k^T
        attn = torch.matmul(q / self.temperature, k.transpose(2,3))

        if mask is not None:
            # 把mask中为0的数置为-1e9, 用于decoder中的masked self-attention
            attn = attn.masked_fill(mask == 0, -1e9)

        # dim=-1表示对最后一维softmax
        attn = self.dropout(F.softmax(attn, dim=-1))
        output = torch.matmul(attn, v)

        return output, attn

class AttentionBlock(nn.Module):
    def __init__(self, in_channels):
        super(AttentionBlock, self).__init__()
        self.conv = nn.Conv2d(in_channels, 1, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        attention = self.conv(x)
        attention = self.sigmoid(attention)
        return x * attention

class ResidualAttentionUNet(nn.Module):
    def __init__(self, in_channels=1, out_channels=1, init_features=32):
        super(ResidualAttentionUNet, self).__init__()

        features = init_features
        self.encoder1 = ResidualBlock(in_channels, features)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.encoder2 = ResidualBlock(features, features * 2)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.encoder3 = ResidualBlock(features * 2, features * 4)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        # self.encoder4 = ResidualBlock(features * 4, features * 8)
        # self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)

        # self.bottleneck = ResidualBlock(features * 8, features * 16)
        self.bottleneck = ResidualBlock(features * 4, features * 4)

        # self.upconv4 = nn.ConvTranspose2d(features * 16, features * 8, kernel_size=2, stride=2)
        # self.decoder4 = ResidualBlock(features * 16, features * 8)
        # self.attention4 = AttentionBlock(features * 8)
        self.upconv3 = nn.ConvTranspose2d(features * 8, features * 4, kernel_size=2, stride=2)
        self.decoder3 = ResidualBlock(features * 8, features * 4)
        self.attention3 = AttentionBlock(features * 4)
        self.upconv2 = nn.ConvTranspose2d(features * 4, features * 2, kernel_size=2, stride=2)
        self.decoder2 = ResidualBlock(features * 4, features * 2)
        self.attention2 = AttentionBlock(features * 2)
        self.upconv1 = nn.ConvTranspose2d(features * 2, features, kernel_size=2, stride=2)
        self.decoder1 = ResidualBlock(features * 2, features)
        self.attention1 = AttentionBlock(features)
        self.conv = nn.Conv2d(in_channels=features, out_channels=out_channels, kernel_size=1)

    def forward(self, x): #适用于20x20输入，下采样三次防止奇数降维丢失
        enc1 = self.encoder1(x)
        enc2 = self.encoder2(self.pool1(enc1))
        enc3 = self.encoder3(self.pool2(enc2))

        bottleneck = self.bottleneck(enc3)

        dec3 = bottleneck
        dec3 = torch.cat((dec3, enc3), dim=1)
        dec3 = self.decoder3(dec3)
        dec3 = self.attention3(dec3)

        dec2 = self.upconv2(dec3)
        dec2 = torch.cat((dec2, enc2), dim=1)
        dec2 = self.decoder2(dec2)
        dec2 = self.attention2(dec2)

        dec1 = self.upconv1(dec2)
        dec1 = torch.cat((dec1, enc1), dim=1)
        dec1 = self.decoder1(dec1)
        dec1 = self.attention1(dec1)

        return torch.sigmoid(self.conv(dec1))


press_train = np.loadtxt(r"E:\Python\neural opreator\sparse reconstruction\稀疏重构3d\data20003d\press_train3D2(1time).txt")  # (1000,2000)
press_test = np.loadtxt(r"E:\Python\neural opreator\sparse reconstruction\稀疏重构3d\data20003d\press_test3D2(1time).txt")  # (500,2000)
sw_train = np.loadtxt(r"E:\Python\neural opreator\sparse reconstruction\稀疏重构3d\data20003d\sw_train3D2(1time).txt")  # (1000,2000)
sw_test = np.loadtxt(r"E:\Python\neural opreator\sparse reconstruction\稀疏重构3d\data20003d\sw_test3D2(1time).txt")  # (500,2000)

ncell = 20*20*5
ntrain = 500
ntest = 100
height = 5
length = 20
press_train = press_train[:ntrain]
sw_train = sw_train[:ntrain]
press_test = press_test[:ntest]
sw_test = sw_test[:ntest]

# Normalize train data
scale_p = np.max(press_train, axis=0)-np.min(press_train, axis=0)
min_p = np.min(press_train, axis=0)
for i in range(len(press_train[0])):
    if scale_p[i] < 1e-10:
        scale_p[i] = press_train[i][0]
press_train = (press_train-min_p)/scale_p
press_train = press_train.reshape((ntrain, height, length, length))  # (500,5,20,20)
press_train = torch.tensor(press_train).cuda().to(torch.float32)
print(press_train.shape)

# Normalize train test
press_test = (press_test-min_p)/scale_p
press_test = press_test.reshape((ntest, height, length, length))  # (500,5,20,20)
press_test = torch.tensor(press_test).cuda().to(torch.float32)
print(press_test.shape)

scale_sw = np.max(sw_train, axis=0)-np.min(sw_train,axis=0)
min_sw = np.min(sw_train,axis=0)
for i in range(len(sw_train[0])):
    if scale_sw[i]<1e-10:
        scale_sw[i] = sw_train[i][0]
sw_train = (sw_train-min_sw)/scale_sw
sw_train = sw_train.reshape((ntrain, height, length, length))  # (1000,5,20,20)
sw_train = torch.tensor(sw_train).cuda().to(torch.float32)

sw_test = (sw_test-min_sw)/scale_sw
sw_test = sw_test.reshape((ntest, height, length, length))  # (500,5,20,20)
sw_test = torch.tensor(sw_test).cuda().to(torch.float32)

in_channels = 5
out_channels = 5

inputtensor = sw_train    # (1000,5,20,20)
labels = press_train.reshape(ntrain, ncell)   # (1000,5,20,20)
print(inputtensor.shape)
print(labels.shape)

inputtensor2 = sw_test   # (500,5,20,20)
labels2 = press_test.reshape(ntest, ncell)    # (500,2000)
print(inputtensor2.shape)
print(labels2.shape)

nepochs=1000
print("define NN model, criterion, optimizer and scheduler")
model = ResidualAttentionUNet(in_channels=in_channels, out_channels=out_channels)
model.cuda()
# 设置损失函数和优化器
learning_rate = 0.001
criterion = torch.nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
# scheduler = torch.optim.lr_scheduler.StepLR(optimizer,step_size=100,gamma = 0.991)
print("训练模型")
f = open(f'allloss500-train-3d-raunet-sw2press.txt', 'w')
f2 = open(f'allloss100-test-3d-raunet-sw2press.txt', 'w')
best_model_wts = copy.deepcopy(model.state_dict())
starttime = time.time()
lowestloss = 10000000000
for epoch in range(nepochs):
    outputs = model(inputtensor)  # on gpu
    outputs = outputs.reshape((ntrain, ncell))
    loss = criterion(outputs, labels)
    optimizer.zero_grad()
    loss.backward()  # loss.backward(torch.ones_like(loss))
    optimizer.step()
    # scheduler.step()
    f.write("%e\n" % loss)
    if epoch % 10 == 0:
        print(epoch)
        print(loss)
    del outputs  # 删除变量
    torch.cuda.empty_cache()  # 可选：立即释放内存
    outputs2 = model(inputtensor2).reshape((ntest, ncell))  # on gpu
    #outputs2 = outputs2.reshape((nrealtest*nt, ncell))
    loss2 = criterion(outputs2, labels2)
    f2.write("%e\n" % loss2)
    if epoch % 10 == 0:
        print(loss2)
    if loss2 < lowestloss:
        lowestloss = loss2
        best_model_wts = copy.deepcopy(model.state_dict())
    del outputs2  # 删除变量
    torch.cuda.empty_cache()  # 可选：立即释放内存

endtime = time.time()
print('time cost: ', endtime-starttime)
print('Lowest Loss: ', lowestloss)
model.load_state_dict(best_model_wts)
name = f'NNmodel-3d-raunet-sw2press-{ntrain}samples-{nepochs}epochs.pkl'
torch.save(model, name)
