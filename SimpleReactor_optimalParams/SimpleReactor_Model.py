# Model revision 2026-11-18: slots 7:10 are total moments N0,N1,N2.
# Legacy X0/X1/X2 names in this module refer to total moments, not dead chains.
import torch
import torch.nn as nn
import time
import numpy as np
from collections import OrderedDict
from torch.utils.data import DataLoader, TensorDataset,Dataset

# 批处理的时候使用
class CustomDataset(Dataset):
    def __init__(self, data, labels):
        self.data = data
        self.labels = labels

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx]
        label = self.labels[idx]
        return sample, label
class DNN(nn.Module):
    def __init__(self, layers):

        super(DNN, self).__init__()
        self.depth = len(layers) - 1
        self.activation = nn.Tanh                                       # Activation function for each layer
        layer_list = list()

        for i in range(self.depth - 1):
            layer_list.append(('Linear_Layer_%d'% i, nn.Linear(layers[i], layers[i + 1])))      # Linear layer
            layer_list.append(('Tanh_Layer_%d' % i, self.activation()))                         # Activation layer

        layer_list.append(('Layer_%d' % (self.depth - 1), nn.Linear(layers[-2], layers[-1])))   # Append solution layer to list
        layerDict = OrderedDict(layer_list)                                                     # Recalls the order of entries
        self.layers = nn.Sequential(layerDict)

    def xavier_init(self):
        # 使用Xavier初始化网络权重
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)

    def init_normal(self):
        for m in self.modules():
            if type(m) == nn.Linear:
                nn.init.kaiming_normal_(m.weight)

    def constant_init(self, val):
        # 使用常数初始化网络权重和偏置
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.constant_(m.weight, val)
                nn.init.constant_(m.bias, val)

    # Forward pass of the network to predict y
    def forward(self, x):
        out = self.layers(x)
        return out



class PINN_Model():
    def __init__(self, input_x, input_t, x_obs, t_obs, x_i, t_i, params, device, layers,num_epochs,weights,lr,
                 gradient_weight=0.0, loss_threshold=None):
        # 变为张量
        self.num_epochs=num_epochs
        self.gradient_weight = gradient_weight
        self.loss_threshold = loss_threshold
        order = np.argsort(t_obs.reshape(-1))
        x_obs = x_obs[order]
        t_obs = t_obs[order]
        self.x_train = torch.from_numpy(input_x).float().requires_grad_(True).to(device)
        self.t_train = torch.from_numpy(input_t).float().requires_grad_(True).to(device)
        x_obs= torch.from_numpy(x_obs).float().requires_grad_(True).to(device)
        labels_X0 = x_obs[:, 7:8]
        labels_X1 = x_obs[:, 8:9]
        labels_X2 = x_obs[:, 9:10]
        self.x_obs = torch.cat((labels_X0, labels_X1, labels_X2), dim=1)
        self.t_obs = torch.from_numpy(t_obs).float().requires_grad_(True).to(device)
        self.x_i = torch.from_numpy(x_i).float().requires_grad_(True).to(device)
        self.t_i = torch.from_numpy(t_i).float().requires_grad_(True).to(device)
        self.params = nn.Parameter(torch.from_numpy(params).float().requires_grad_(True).to(device))
        self.dnn = DNN(layers).to(device)
        self.dnn.register_parameter('params',self.params)
        self.loss_method = nn.MSELoss()
        self.optimizer = torch.optim.Adam(self.dnn.parameters(),lr=lr, betas = (0.9,0.99),eps = 10**-15)
        self.dnn.init_normal()
        self.weights = weights
        # 创建 观测点的数据集




    def net_y(self,t):
        y= self.dnn(t)
        y = self.output_transform(t,y)
        return y

    def loss_init(self):
        y =self.net_y(self.t_i)
        y = y.view(len(y), -1)
        init_loss = self.loss_method(y, self.x_i)
        return init_loss


    def ode_system(self,t, y,params):
        C = y[:, 0:1]
        S0 = y[:, 1:2]
        M = y[:, 2:3]
        H2 = y[:, 3:4]

        Y0 = y[:, 4:5]
        Y1 = y[:, 5:6]
        Y2 = y[:, 6:7]

        X0 = y[:, 7:8]
        X1 = y[:, 8:9]
        X2 = y[:, 9:10]

        SX0 = y[:, 10:11]
        SX1 = y[:, 11:12]
        SX2 = y[:, 12:13]

        # 操作变量
        Min = 60 * 2 / 600
        Cin = 60 * 7.78e-7 / 600
        Sin = 60 * 7.78e-4 / 600
        Hin = 60 * 0.005 / 600
        tau = 10
        s = 60 * 1 / 600

        dt1 = t - t.new_tensor([60 * 1.5 * 0.01])
        dt2 = t - t.new_tensor([60 * 3.0 * 0.01])
        dt3 = t - t.new_tensor([60 * 4.5 * 0.01])

        # 导入估计参数
        kp_ = params[0]
        ktb_ = params[1]
        ktH_ = params[2]
        kd_ =params[3]
        kCSA0_ =params[4]

        kp = kp_ * 1e4 * 60
        ki = kp
        ktb = ktb_ * 10 * 60
        # ktb = 5 * 60
        # ktH = 0.5e3 * 60
        ktH = ktH_ * 1e3 * 60
        # kd = 0.001 * 60
        kd = kd_ * 60
        # kCSA0 = 0.9e5 * 60
        kCSA0 = kCSA0_ * 1e5 * 60
        kCSA = kCSA0

        # 微分方程
        time_scale = 100.0
        dCdt   = torch.autograd.grad(outputs=C, inputs=t, grad_outputs=torch.ones_like(C), create_graph=True)[0] / time_scale
        dS0dt  = torch.autograd.grad(outputs=S0, inputs=t, grad_outputs=torch.ones_like(S0), create_graph=True)[0] / time_scale
        dMdt   = torch.autograd.grad(outputs=M, inputs=t, grad_outputs=torch.ones_like(M), create_graph=True)[0] / time_scale
        dH2dt  = torch.autograd.grad(outputs=H2, inputs=t, grad_outputs=torch.ones_like(H2), create_graph=True)[0] / time_scale
        dY0dt  = torch.autograd.grad(outputs=Y0, inputs=t, grad_outputs=torch.ones_like(Y0), create_graph=True)[0] / time_scale
        dY1dt  = torch.autograd.grad(outputs=Y1, inputs=t, grad_outputs=torch.ones_like(Y1), create_graph=True)[0] / time_scale
        dY2dt  = torch.autograd.grad(outputs=Y2, inputs=t, grad_outputs=torch.ones_like(Y2), create_graph=True)[0] / time_scale
        dX0dt  = torch.autograd.grad(outputs=X0, inputs=t, grad_outputs=torch.ones_like(X0), create_graph=True)[0] / time_scale
        dX1dt  = torch.autograd.grad(outputs=X1, inputs=t, grad_outputs=torch.ones_like(X1), create_graph=True)[0] / time_scale
        dX2dt  = torch.autograd.grad(outputs=X2, inputs=t, grad_outputs=torch.ones_like(X2), create_graph=True)[0] / time_scale
        dSX0dt = torch.autograd.grad(outputs=SX0, inputs=t, grad_outputs=torch.ones_like(SX0), create_graph=True)[0] / time_scale
        dSX1dt = torch.autograd.grad(outputs=SX1, inputs=t, grad_outputs=torch.ones_like(SX1), create_graph=True)[0] / time_scale
        dSX2dt = torch.autograd.grad(outputs=SX2, inputs=t, grad_outputs=torch.ones_like(SX2), create_graph=True)[0] / time_scale

        # 输出微分方程误差
        fit1 = dCdt + (ki * M + kd + s) * C - (ktb + ktH * H2 + kCSA0 * S0) * Y0 - Cin
        fit2 = dS0dt + (kCSA0 * Y0 + s) * S0 - Sin - 0.5 * (torch.sign(dt2) + 1) * Sin
        fit3 = dMdt + (ki * C + kp * Y0 + s) * M - Min - 0.5 * (torch.sign(dt1) + 1) * Min
        fit4 = dH2dt + (ktH * Y0 + s) * H2 - Hin - 0.5 * (torch.sign(dt3) + 1) * Hin

        fit5 = dY0dt - (ki * M * C) + (ktb + ktH * H2 + kd + kCSA0 * S0 + s) * Y0
        fit6 = dY1dt - (ki * M * C) - (kp * M * Y0) + (ktb + ktH * H2 + kd + kCSA0 * S0 + kCSA * SX0 + s) * Y1 - kCSA * SX1 * Y0
        fit7 = dY2dt - (ki * M * C) - (kp * M * (Y0 + 2 * Y1)) + (ktb + ktH * H2 + kd + kCSA0 * S0 + kCSA * SX0 + s) * Y2 - kCSA * SX2 * Y0

        fit8 = dX0dt - ki * M * C + s * X0
        fit9 = dX1dt - ki * M * C - kp * M * Y0 + s * X1
        fit10 = dX2dt - ki * M * C - kp * M * Y0 - 2 * kp * M * Y1 + s * X2

        fit11 = dSX0dt - kCSA0 * S0 * Y0 + s * SX0
        fit12 = dSX1dt - (kCSA0 * S0 + kCSA * SX0) * Y1 + (kCSA * Y0 + s) * SX1
        fit13 = dSX2dt - (kCSA0 * S0 + kCSA * SX0) * Y2 + (kCSA * Y0 + s) * SX2

        loss1 = self.loss_method(fit1, torch.zeros_like(fit1))
        loss2 = self.loss_method(fit2, torch.zeros_like(fit2))
        loss3 = self.loss_method(fit3, torch.zeros_like(fit3))
        loss4 = self.loss_method(fit4, torch.zeros_like(fit4))
        loss5 = self.loss_method(fit5, torch.zeros_like(fit5))
        loss6 = self.loss_method(fit6, torch.zeros_like(fit6))
        loss7 = self.loss_method(fit7, torch.zeros_like(fit7))
        loss8 = self.loss_method(fit8, torch.zeros_like(fit8))
        loss9 = self.loss_method(fit9, torch.zeros_like(fit9))
        loss10= self.loss_method(fit10, torch.zeros_like(fit10))
        loss11= self.loss_method(fit11, torch.zeros_like(fit11))
        loss12= self.loss_method(fit12, torch.zeros_like(fit12))
        loss13= self.loss_method(fit13, torch.zeros_like(fit13))

        #给loss 进行加权
        loss_list=[loss1,loss2,loss3,loss4,loss5,loss6,loss7,loss8,loss9,loss10,loss11,loss12,loss13]
        total_loss = sum(weight * loss for weight, loss in zip(self.weights[:13], loss_list))
        return total_loss

        # return loss1 + loss2 + loss3 + loss4 + loss5 + loss6 + loss7 + loss8 + loss9 + loss10 + loss11 + loss12 + loss13
    def loss_obs(self):
        y = self.net_y(self.t_obs)
        out = y.view(len(y), -1)
        out_X0 = out[:, 7:8]
        out_X1 = out[:, 8:9]
        out_X2 = out[:, 9:10]
        obs1=self.x_obs[:,0].view(len(self.x_obs[:,0]), -1)
        obs2=self.x_obs[:,1].view(len(self.x_obs[:,1]), -1)
        obs3 = self.x_obs[:, 2].view(len(self.x_obs[:, 2]), -1)

        fit1 = self.loss_method(out_X0, obs1)
        fit2 = self.loss_method(out_X1, obs2)
        fit3 = self.loss_method(out_X2, obs3)

        # 加权
        obs_loss = self.weights[13]*fit1 + self.weights[14]*fit2 + self.weights[15]*fit3
        return obs_loss

        # 直接相加
        # return  fit1+fit2+fit3

    def loss_gradient(self):
        if self.gradient_weight == 0.0 or len(self.t_obs) < 2:
            return torch.zeros((), device=self.t_obs.device)

        midpoint = ((self.t_obs[1:] + self.t_obs[:-1]) / 2).detach().requires_grad_(True)
        prediction = self.net_y(midpoint)[:, 7:10]
        prediction_gradient = torch.cat([
            torch.autograd.grad(
                outputs=prediction[:, index:index + 1],
                inputs=midpoint,
                grad_outputs=torch.ones_like(prediction[:, index:index + 1]),
                create_graph=True
            )[0]
            for index in range(3)
        ], dim=1)
        observed_gradient = (
            (self.x_obs[1:] - self.x_obs[:-1]) /
            (self.t_obs[1:] - self.t_obs[:-1])
        )
        scale = observed_gradient.abs().mean(dim=0, keepdim=True).detach().clamp_min(1e-12)
        gradient_loss = self.loss_method(
            prediction_gradient / scale,
            observed_gradient / scale
        )
        return self.gradient_weight * gradient_loss

    def loss_total(self):
        y = self.net_y(self.t_train)
        params = self.params
        ode_loss = self.ode_system(self.t_train, y, params)
        # init_loss = self.loss_init()
        obs_loss = self.loss_obs()
        gradient_loss = self.loss_gradient()
        return ode_loss + obs_loss + gradient_loss

    def output_transform(self,t, y):
        factor = torch.tanh(t)
        return self.x_train[0].detach() + factor * y.new_tensor(
            [1e-10, 1e-6, 1e-2, 1e-4, 1e-8, 1e-5, 0.01, 1e-4, 0.1, 1e2, 1e-5, 0.01, 1e2]) * y

    def train(self):
        model = self.dnn
        model.xavier_init()
        num_epochs = self.num_epochs
        start_time = time.time()
        epoch_to_threshold = None
        decay_rate=0.3
        scheduler_c = torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=num_epochs, gamma=decay_rate)
        for epoch in range(num_epochs):
            loss = self.loss_total()
            # 反向传播和优化
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            scheduler_c.step()
            if self.loss_threshold is not None and epoch_to_threshold is None and loss.item() <= self.loss_threshold:
                epoch_to_threshold = epoch + 1
            if (epoch + 1) % 100 == 0:
                print(f'Epoch [{epoch + 1}/{num_epochs}], Loss: {loss.item():.4f}', flush=True)
        end_time = time.time()  # 记录训练结束时间
        print("训练完成", flush=True)
        print("训练时间：{:.2f}秒".format(end_time - start_time), flush=True)
        print("最终params",self.params, flush=True)
        return {
            "elapsed_seconds": end_time - start_time,
            "epochs_to_threshold": epoch_to_threshold,
            "final_loss": loss.item(),
            "estimated_params": self.params.detach().cpu().numpy().tolist()
        }



















