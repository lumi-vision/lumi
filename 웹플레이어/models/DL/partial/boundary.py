"""Boundary residual for the frozen TextureSAM-distilled LUMI student."""
import torch
from torch import nn
from torch.nn import functional as F


def conv(in_channels, out_channels, dilation=1):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=dilation, dilation=dilation, bias=False),
        nn.BatchNorm2d(out_channels), nn.SiLU())


class Boundary(nn.Module):
    def __init__(self):
        super().__init__()
        self.detail = conv(9, 12)
        self.context = nn.Sequential(conv(12, 20), conv(20, 20, 2), conv(20, 16, 3))
        self.decode = nn.Sequential(conv(28, 12), nn.Conv2d(12, 1, 1))
        nn.init.zeros_(self.decode[-1].weight)
        nn.init.zeros_(self.decode[-1].bias)

    def forward(self, image, base):
        def mean(x, k):
            return F.avg_pool2d(x, k, 1, k // 2, count_include_pad=False)
        gray = .114*image[:, :1] + .587*image[:, 1:2] + .299*image[:, 2:]
        high = gray - mean(gray, 5)
        prob = base.sigmoid()
        desc = torch.cat([image*2-1, high*5, mean(high.abs(), 5)*5,
                          mean(high.abs(), 13)*5, prob*2-1,
                          base.clamp(-10, 10)/10, mean(prob, 9)-prob], dim=1)
        features = self.detail(desc)
        low = self.context(F.avg_pool2d(features, 2))
        joined = torch.cat([features, F.interpolate(low, size=features.shape[-2:],
                                                      mode='bilinear', align_corners=False)], 1)
        return base.clamp(-9, 9) + 9*torch.tanh(self.decode(joined).float()/9)
