"""LUMI single-pass pattern mask. Inference only needs torch, OpenCV and NumPy."""
from pathlib import Path
import cv2
import numpy as np
import torch
from torch import nn
from .boundary import Boundary
import torch.nn.functional as F

SIZE = (448,224)
DEFAULT = Path(__file__).with_name("student.pt")


def block(cin,cout,stride=1):
    return nn.Sequential(nn.Conv2d(cin,cout,3,stride,1,bias=False),
                         nn.BatchNorm2d(cout),nn.SiLU(inplace=True))


class Student(nn.Module):
    def __init__(self):
        super().__init__()
        self.entry=nn.Sequential(block(4,16,2),block(16,16))
        self.middle=nn.Sequential(block(16,24,2),block(24,24))
        self.deep=nn.Sequential(block(24,32,2),block(32,32))
        self.context=nn.Sequential(block(32,48,2),block(48,48))
        self.up3=block(80,24)
        self.up2=block(48,16)
        self.up1=block(32,16)
        self.out=nn.Conv2d(16,1,1)

    @staticmethod
    def join(low,high):
        return torch.cat([F.interpolate(low,size=high.shape[-2:],mode='bilinear',
                                        align_corners=False),high],1)

    def forward(self,bgr):
        gray=.114*bgr[:,0:1]+.587*bgr[:,1:2]+.299*bgr[:,2:3]
        hp=gray-F.avg_pool2d(gray,7,1,3,count_include_pad=False)
        a=self.entry(torch.cat([(bgr-.5)*2,4*hp],1))
        b=self.middle(a)
        c=self.deep(b)
        d=self.up3(self.join(self.context(c),c))
        d=self.up2(self.join(d,b))
        d=self.up1(self.join(d,a))
        return F.interpolate(self.out(d),size=gray.shape[-2:],mode='bilinear',align_corners=False)


class StudentSegmenter:
    """Accept the same BGR uint8 list as LUMI-Pattern.dual.MaskModel."""
    def __init__(self,device='auto',weights=DEFAULT, *, refine_edges=True):
        if device=='auto':
            device='cuda' if torch.cuda.is_available() else 'cpu'
        self.device=torch.device(device)
        state=torch.load(weights,weights_only=True,map_location='cpu')
        if tuple(state['input'])!=SIZE:raise ValueError('Model input size mismatch')
        self.net=Student()
        self.net.load_state_dict(state['weights'],strict=True)
        self.net.eval().to(self.device,memory_format=torch.channels_last)

        self.edge = None
        if refine_edges:
            edge = torch.load(DEFAULT.with_name("boundary.pt"), map_location="cpu", weights_only=True)
            self.edge = Boundary()
            self.edge.load_state_dict(edge["weights"])
            self.edge.eval().to(self.device, memory_format=torch.channels_last)

    @torch.inference_mode()
    def predict(self,frames):
        if not frames:return []
        if any(a.ndim!=3 or a.shape[-1]!=3 or a.dtype!=np.uint8 for a in frames):
            raise ValueError('Expected BGR uint8 frames')
        images=np.stack([cv2.resize(f,SIZE,interpolation=cv2.INTER_AREA) for f in frames])
        x=torch.from_numpy(images).to(self.device).permute(0,3,1,2).float()/255
        logits = self.net(x)
        if self.edge is not None:
            logits = self.edge(x, logits)
        p = logits.sigmoid()[:, 0].cpu().numpy()
        return [cv2.resize(m,(f.shape[1],f.shape[0]),interpolation=cv2.INTER_LINEAR)
                for m,f in zip(p,frames)]

    def mask(self,frame,detected):
        if not detected:return np.zeros(frame.shape[:2],dtype=bool)
        return self.predict([frame])[0]>=.5
