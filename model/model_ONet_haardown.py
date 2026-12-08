import torch
import torch.nn as nn
from model.model_ONet import ONet


class ResidualHaarDownsample(nn.Module):
    """Keep max-pool as the main path and add a small Haar high-frequency residual."""
    def __init__(self, channels, alpha_init=0.05):
        super().__init__()
        self.pool = nn.MaxPool2d(2, 2)
        self.high_proj = nn.Sequential(
            nn.Conv2d(channels * 3, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.gate = nn.Sequential(
            nn.Conv2d(channels * 4, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, 1),
            nn.Sigmoid(),
        )
        self.alpha = nn.Parameter(torch.tensor(float(alpha_init)))

    def forward(self, x):
        x00 = x[..., 0::2, 0::2]
        x01 = x[..., 0::2, 1::2]
        x10 = x[..., 1::2, 0::2]
        x11 = x[..., 1::2, 1::2]
        ll = (x00 + x01 + x10 + x11) * 0.5
        lh = (x00 - x01 + x10 - x11) * 0.5
        hl = (x00 + x01 - x10 - x11) * 0.5
        hh = (x00 - x01 - x10 + x11) * 0.5
        high = torch.cat([lh, hl, hh], dim=1)
        residual = self.gate(torch.cat([ll, high], dim=1)) * self.high_proj(high)
        return self.pool(x) + self.alpha * residual


class ONet_HaarDownResidualLate(ONet):
    """O-Net with residual Haar decoupled downsampling at the deepest two branches."""
    def __init__(self, num_classes, input_channels, block, num_blocks, nb_filter, deep_supervision=False):
        super().__init__(num_classes, input_channels, block, num_blocks, nb_filter, deep_supervision)
        self.res_haar_down4 = ResidualHaarDownsample(nb_filter[3], alpha_init=0.05)
        self.res_haar_odown4 = ResidualHaarDownsample(nb_filter[3], alpha_init=0.05)

    def forward(self, input):
        x0_0 = self.conv0_0(input)
        x1_0 = self.conv1_0(self.pool(x0_0))
        O1_0 = self.Oconv1_0(self.pool(x0_0))

        x0_1 = self.conv0_1(torch.cat([x0_0, self.up(x1_0), self.up(O1_0)], 1))

        x2_0 = self.conv2_0(self.pool(x1_0))
        x1_1 = self.conv1_1(torch.cat([x1_0, self.up(x2_0), self.down(x0_1)], 1))
        O2_0 = self.Oconv2_0(self.pool(O1_0))
        O1_1 = self.Oconv1_1(torch.cat([O1_0, self.up(O2_0), self.down(x0_1)], 1))

        x0_2 = self.conv0_2(torch.cat([x0_0, x0_1, self.up(x1_1), self.up(O1_1)], 1))

        x3_0 = self.conv3_0(self.pool(x2_0))
        x2_1 = self.conv2_1(torch.cat([x2_0, self.up(x3_0), self.down(x1_1)], 1))
        x1_2 = self.conv1_2(torch.cat([x1_0, x1_1, self.up(x2_1), self.down(x0_2)], 1))
        O3_0 = self.Oconv3_0(self.pool(O2_0))
        O2_1 = self.Oconv2_1(torch.cat([O2_0, self.up(O3_0), self.down(O1_1)], 1))
        O1_2 = self.Oconv1_2(torch.cat([O1_0, O1_1, self.up(O2_1), self.down(x0_2)], 1))

        x0_3 = self.conv0_3(torch.cat([x0_0, x0_1, x0_2, self.up(x1_2), self.up(O1_2)], 1))

        x4_0 = self.conv4_0(self.res_haar_down4(x3_0))
        x3_1 = self.conv3_1(torch.cat([x3_0, self.up(x4_0), self.down(x2_1)], 1))
        x2_2 = self.conv2_2(torch.cat([x2_0, x2_1, self.up(x3_1), self.down(x1_2)], 1))
        x1_3 = self.conv1_3(torch.cat([x1_0, x1_1, x1_2, self.up(x2_2), self.down(x0_3)], 1))
        O4_0 = self.Oconv4_0(self.res_haar_odown4(O3_0))
        O3_1 = self.Oconv3_1(torch.cat([O3_0, self.up(O4_0), self.down(O2_1)], 1))
        O2_2 = self.Oconv2_2(torch.cat([O2_0, O2_1, self.up(O3_1), self.down(O1_2)], 1))
        O1_3 = self.Oconv1_3(torch.cat([O1_0, O1_1, O1_2, self.up(O2_2), self.down(x0_3)], 1))

        x0_4 = self.conv0_4(torch.cat([x0_0, x0_1, x0_2, x0_3, self.up(x1_3), self.up(O1_3)], 1))

        xO4_0 = x4_0 + O4_0
        xO3_1 = x3_1 + O3_1
        xO2_2 = x2_2 + O2_2
        xO1_3 = x1_3 + O1_3

        Final_xO0_4 = self.conv0_4_final(
            torch.cat([self.up_16(self.conv0_4_1x1(xO4_0)), self.up_8(self.conv0_3_1x1(xO3_1)),
                       self.up_4(self.conv0_2_1x1(xO2_2)), self.up(self.conv0_1_1x1(xO1_3)), x0_4], 1))

        if self.deep_supervision:
            return [self.final1(x0_1), self.final2(x0_2), self.final3(x0_3), self.final4(Final_xO0_4)]
        return self.final(Final_xO0_4)
