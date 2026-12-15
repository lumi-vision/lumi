"""Learned foreground refinement for overlap with a repeating background."""
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class PersonRefiner(nn.Module):
    """Combine a fixed semantic prior with trainable local and contextual features."""
    def __init__(self):
        super().__init__()
        from torchvision.models.segmentation import lraspp_mobilenet_v3_large
        self.semantic = lraspp_mobilenet_v3_large(weights=None, weights_backbone=None)
        self.semantic.requires_grad_(False)
        self.register_buffer("mean", torch.tensor([.485, .456, .406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([.229, .224, .225])[None, :, None, None])
        def block(c, d, kernel=3):
            return nn.Sequential(nn.Conv2d(c,d,kernel,padding=kernel//2,bias=False),
                                 nn.BatchNorm2d(d),nn.SiLU())
        self.context = nn.Sequential(block(169,40,1),block(40,32),block(32,12,1))
        self.detail = nn.Sequential(block(20,20),block(20,16),block(16,8),nn.Conv2d(8,1,1))

    @torch.no_grad()
    def features(self, x):
        feats = self.semantic.backbone((x.flip(1)-self.mean)/self.std)
        low, high = feats["low"], feats["high"]
        layer = self.semantic.classifier
        high = layer.cbr(high)*layer.scale(high)
        high = F.interpolate(high, low.shape[2:], mode="bilinear",align_corners=False)
        logits = (layer.low_classifier(low)+layer.high_classifier(high)).float()
        margin = logits[:,15:16]-torch.logsumexp(torch.cat((logits[:,:15],logits[:,16:]),1),1,keepdim=True)
        return torch.cat([low,high,margin.clamp(-10,10)/10],1),margin

    def forward(self, x, pattern):
        feats, margin = self.features(x)
        def resize(t, size):
            return F.interpolate(t,size,mode="bilinear",align_corners=False)
        def mean(t,k):
            return F.avg_pool2d(t,k,1,k//2,count_include_pad=False)
        size = x.shape[-2:]
        half = (size[0]//2,size[1]//2)
        context = resize(self.context(feats),half)
        prior = resize(margin,half)
        gray = .114*x[:,0:1]+.587*x[:,1:2]+.299*x[:,2:3]
        high = (gray-mean(gray,5)).abs()
        signals = torch.cat([x*2-1,high*6,mean(high,7)*5,pattern,mean(pattern,9)],1)
        residual = self.detail(torch.cat([context,resize(signals,half),prior.clamp(-9,9)/9],1))
        return resize(residual.float()+prior.clamp(-7,7)*.48,size),resize(prior,size)


class PersonMasks:
    def __init__(self, device):
        self.device=device
        self.model=PersonRefiner()
        path=Path(__file__).with_name("person.pt")
        data=torch.load(path, map_location="cpu", weights_only=True)
        self.model.load_state_dict(data["weights"],strict=True)
        self.model.eval().to(device,memory_format=torch.channels_last)

    @torch.inference_mode()
    def predict(self, frames, patterns):
        if not frames:return []
        w,h=448,256
        x=np.stack([cv2.resize(a,(w,h),interpolation=cv2.INTER_AREA) for a in frames])
        p=np.stack([cv2.resize(a,(w,h),interpolation=cv2.INTER_AREA) for a in patterns])
        x=torch.from_numpy(x).to(self.device).permute(0,3,1,2).float()/255
        p=torch.from_numpy(p).to(self.device)[:,None]
        score,prior=self.model(x,p)
        return list(zip(score.sigmoid()[:,0].cpu().numpy(),prior.sigmoid()[:,0].cpu().numpy()))

    def __call__(self, indices, frames, patterns):
        if not hasattr(self, "cache"):
            self.cache = {}
        missing = [j for j,i in enumerate(indices) if i not in self.cache]
        if missing:
            pairs = self.predict([frames[j] for j in missing], [patterns[j] for j in missing])
            for j, pair in zip(missing, pairs):
                mask = protection(pair, (448, 256))
                self.cache[indices[j]] = None if mask is None else np.rint(mask*255).astype(np.uint8)
            # Bound memory for long videos even when every frame contains people.
            while len(self.cache) > 1024:
                self.cache.pop(next(iter(self.cache)))
        return {i:self.cache.get(i) for i in indices}

def protection(pair, size):
    """Keep confident foreground. The broad prior alone misses edges and hands."""
    learned, prior = pair
    if np.count_nonzero(prior > .42) < max(1, prior.size // 1500):
        return None
    # Allow the finer mask to follow a silhouette slightly beyond the coarse prior.
    near = cv2.dilate(prior, np.ones((11, 11), np.uint8))
    confidence = np.clip((.55 * prior + .45 * near - .10) / .36, 0, 1)
    alpha = confidence * np.clip((learned - .24) / .54, 0, 1)
    if alpha.max() < .15:
        return None
    return cv2.resize(cv2.GaussianBlur(alpha, (5, 5), .95), size)
