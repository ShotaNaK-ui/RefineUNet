# loss_landmark_3d_zyx.py
import torch
import torch.nn as nn
import torch.nn.functional as F


try:
    from mmdet.models.builder import LOSSES
except Exception:
    from mmdet.models.losses.builder import LOSSES  # 一部フォーク向け

@LOSSES.register_module()
class LandmarkLoss3D(nn.Module):
    """
    pred:   [B,1,D,H,W] または [B,D,H,W] の sigmoid ヒートマップ
    gt_zyx: [B,3]  画像次元[D,H,W]に対応する (z,y,x) ボクセル座標
    group_ids(任意): [B] 同一症例・同一LMの別クロップを同じIDに
    """
    def __init__(self, sigma=2.0, use_focal=False, focal_alpha=0.25, focal_gamma=2.0,
                 w_heatmap=1.0, w_coord=1.0):
        super().__init__()
        self.sigma = float(sigma)
        self.use_focal = use_focal
        self.fa, self.fg = float(focal_alpha), float(focal_gamma)
        self.wh, self.wc= float(w_heatmap), float(w_coord)

    @staticmethod
    def _ensure_5d(x):
        return x.unsqueeze(1) if x.dim()==4 else x

    def _gauss_gt(self, B,D,H,W, gt, device, dtype):
        z = torch.arange(D, device=device, dtype=dtype).view(1,1,D,1,1)
        y = torch.arange(H, device=device, dtype=dtype).view(1,1,1,H,1)
        x = torch.arange(W, device=device, dtype=dtype).view(1,1,1,1,W)
        mu = gt.to(device=device, dtype=dtype).view(B,3,1,1,1)  # (z,y,x)
        s2 = self.sigma**2
        g = torch.exp(-0.5*(((z-mu[:,0])**2 + (y-mu[:,1])**2 + (x-mu[:,2])**2)/s2))  # [B,1,D,H,W]
        print("g shape is ",g.shape)
        g = g / g.amax(dim=(2,3,4), keepdim=True).clamp_min(1e-8)
        return g

    def _heatmap_loss(self, p, g):
        #p = p.clamp_(1e-6, 1-1e-6)
        if self.use_focal:
            pos = -self.fa * (1-p).pow(self.fg) * g * torch.log(p)
            neg = -(1-self.fa) * p.pow(self.fg) * (1-g) * torch.log(1-p)
            return (pos+neg).mean()
        return F.mse_loss(p, g, reduction='mean')

    @staticmethod
    def _softargmax3d(p):
        B,_,D,H,W = p.shape
        w = F.softmax(p.view(B,-1), dim=1)
        z = torch.arange(D, device=p.device, dtype=p.dtype).view(-1,1,1).expand(D,H,W).reshape(-1)
        y = torch.arange(H, device=p.device, dtype=p.dtype).view(1,-1,1).expand(D,H,W).reshape(-1)
        x = torch.arange(W, device=p.device, dtype=p.dtype).view(1,1,-1).expand(D,H,W).reshape(-1)
        cz = (w*z).sum(1); cy = (w*y).sum(1); cx = (w*x).sum(1)
        return torch.stack([cz,cy,cx], dim=1)  # [B,3] (z,y,x)

    def forward(self, pred, gt_zyx, group_ids=None):
        pred = self._ensure_5d(pred)
        B,_,D,H,W = pred.shape
        gt_zyx = gt_zyx.to(device=pred.device, dtype=pred.dtype)

        with torch.no_grad():
            g = self._gauss_gt(B,D,H,W, gt_zyx, pred.device, pred.dtype)

        l_hm   = self._heatmap_loss(pred, g)
        pred_c = self._softargmax3d(pred)
        l_c    = F.l1_loss(pred_c, gt_zyx, reduction='mean')

        print('pred_voxel is ', pred_c.detach(),',true_voxel is ',gt_zyx.detach(),flush=True)
        #loss = self.wh*l_hm + self.wc*l_c + self.wk*l_k
        return {
            'loss_heatmap': self.wh*l_hm,
            'loss_coord': self.wc*l_c,
               }
