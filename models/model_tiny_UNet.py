from mmdet.models.builder import DETECTORS, build_backbone, build_head, build_neck, build_loss
from mmdet.models.detectors.base import BaseDetector
import torch
import torch.nn as nn
import torch.nn.functional as F


class DSConv3DBlock(nn.Module):
    """
    Depthwise Separable 3D Convブロック (2回繰り返し)
    - depthwise: groups=in_ch で各チャネル独立
    - pointwise: 1x1x1 conv でチャネル結合
    - GroupNorm(num_groups=1) は InstanceNorm に近い振る舞いで
      バッチが小さくても安定しやすい & パラメータはごく小さい
    """
    def __init__(self, in_ch, out_ch):
        super().__init__()

        # 1回目
        self.dw1 = nn.Conv3d(
            in_ch, in_ch,
            kernel_size=3, padding=1,
            groups=in_ch, bias=False
        )
        self.gn1 = nn.GroupNorm(num_groups=1, num_channels=in_ch)

        self.pw1 = nn.Conv3d(
            in_ch, out_ch,
            kernel_size=1, bias=False
        )
        self.gn2 = nn.GroupNorm(num_groups=1, num_channels=out_ch)

        # 2回目（out_ch -> out_ch）
        self.dw2 = nn.Conv3d(
            out_ch, out_ch,
            kernel_size=3, padding=1,
            groups=out_ch, bias=False
        )
        self.gn3 = nn.GroupNorm(num_groups=1, num_channels=out_ch)

        self.pw2 = nn.Conv3d(
            out_ch, out_ch,
            kernel_size=1, bias=False
        )
        self.gn4 = nn.GroupNorm(num_groups=1, num_channels=out_ch)

    def forward(self, x):
        # depthwise -> norm/relu -> pointwise -> norm/relu
        x = self.dw1(x)
        x = F.relu(self.gn1(x), inplace=True)
        x = self.pw1(x)
        x = F.relu(self.gn2(x), inplace=True)

        # 2回目
        x = self.dw2(x)
        x = F.relu(self.gn3(x), inplace=True)
        x = self.pw2(x)
        x = F.relu(self.gn4(x), inplace=True)

        return x

@DETECTORS.register_module()
class TinyRefineUNet3D(BaseDetector):
    """
    高精度化用 3D Tiny U-Net
    入力:
      roi_patch:  (B, 2, D, H, W)     # CTのROIパッチ（例: 32x32x32）
      lm_ids:     (B,)                # 0〜49 のランドマークID
    出力:
      heatmap:    (B, 1, D, H, W)     # そのランドマークの高精度局在ヒートマップ

    特徴:
      - ランドマークIDをEmbedding -> 1チャネルの条件マップにして
        CTパッチにconcatする (合計2チャネル入力)
      - base_ch=8スタートで激小
      - Depthwise Separable Convでさらに削減
      - UpsampleはF.interpolate(trilinear)でパラメータ0
    """
    def __init__(self,
                 num_landmarks=50,
                 in_ch_image=2,
                 base_ch=8,
                 cond_emb_dim=4,
                 heatmap_loss=None,
                 train_cfg=None,
                 init_cfg=None,
                 test_cfg=None
                ):
        super().__init__()
        self.heatmap_loss=build_loss(heatmap_loss)

        # ===== ランドマークID条件付け =====
        self.lm_embedding = nn.Embedding(num_landmarks, cond_emb_dim)
        # Embedding(50,4) → Linear(4->1) でスカラー化
        self.lm_to_scalar = nn.Linear(cond_emb_dim, 1)

        # ===== U-Netエンコーダ側 =====
        ch1 = base_ch         # 8
        ch2 = base_ch * 2     # 16
        ch3 = base_ch * 4     # 32  (ボトルネック相当)

        # 入力は (CT 1ch + 条件 1ch) = 2ch
        self.enc1 = DSConv3DBlock(in_ch_image + 1, ch1)   # 2 -> 8
        self.pool1 = nn.MaxPool3d(2)                      # D/2,H/2,W/2

        self.enc2 = DSConv3DBlock(ch1, ch2)               # 8 ->16
        self.pool2 = nn.MaxPool3d(2)                      # D/4,H/4,W/4

        self.enc3 = DSConv3DBlock(ch2, ch3)               # 16->32

        # ===== U-Netデコーダ側 =====
        # upsample enc3 -> enc2解像度, concat(enc2) -> DSConv -> ch2(=16)
        self.dec2 = DSConv3DBlock(ch3 + ch2, ch2)         # 32+16=48 ->16

        # upsample dec2 -> enc1解像度, concat(enc1) -> DSConv -> ch1(=8)
        self.dec1 = DSConv3DBlock(ch2 + ch1, ch1)         # 16+8=24 ->8

        # 最終1x1x1で1chヒートマップ
        self.out_conv = nn.Conv3d(ch1, 1, kernel_size=1)
        self.out_activate=nn.Sigmoid()

    def extract_feat(self,img,lm_ids):
        B, _, D, H, W = img.shape
        
        
        # --- ランドマークIDを条件マップ(1ch)に変換 ---
        emb = self.lm_embedding(lm_ids)      # (B, cond_emb_dim)
        scalar = self.lm_to_scalar(emb)      # (B,1)
        cond_map = scalar.view(B, 1, 1, 1, 1).expand(B, 1, D, H, W)

        x_in = torch.cat([img, cond_map], dim=1)  # (B,2,D,H,W)

        # ----- Encoder -----
        e1 = self.enc1(x_in)      # (B,8,D,H,W)
        x  = self.pool1(e1)       # (B,8,D/2,H/2,W/2)

        e2 = self.enc2(x)         # (B,16,D/2,H/2,W/2)
        x  = self.pool2(e2)       # (B,16,D/4,H/4,W/4)

        e3 = self.enc3(x)         # (B,32,D/4,H/4,W/4)

        # ----- Decoder step 1 -----
        # アップサンプルでD/2,H/2,W/2へ
        x = F.interpolate(e3, size=e2.shape[2:], mode='trilinear', align_corners=False)
        x = torch.cat([e2, x], dim=1)  # (B,16+32=48, D/2,H/2,W/2)
        x = self.dec2(x)               # (B,16,D/2,H/2,W/2)

        # ----- Decoder step 2 -----
        # アップサンプルでD,H,Wへ
        x = F.interpolate(x, size=e1.shape[2:], mode='trilinear', align_corners=False)
        x = torch.cat([e1, x], dim=1)  # (B,8+16=24, D,H,W)
        x = self.dec1(x)               # (B,8,D,H,W)

        # 出力ヒートマップ
        out = self.out_conv(x)         # (B,1,D,H,W)
        out=self.out_activate(out)
        return out
        
    def forward_train(self, img,
                      img_metas,
                      **kwargs):
        """
        roi_patch: (B,1,D,H,W)
        lm_ids:    (B,)
        """
        lmids=[]
        true_points=[]
        for i in range(img_metas.__len__()):
            im_info = img_metas[i][0]
            lmids.append(im_info["lm_index"])
            true_points.append(im_info["true_point"])
        # print("imids=",lmids)
        # print("truepoint=",true_points)
        lmids=torch.tensor(lmids, dtype=torch.long).to(img.device)
        true_points=torch.stack(true_points).to(img.device)
        # print("imids=",lmids.shape)
        #print("truepoint=",true_points.shape)
        
        out=self.extract_feat(img,lmids)
        loss_res=self.heatmap_loss(out,true_points)

        return loss_res
        
    def simple_test(self, img, true_point,img_metas, proposals=None, rescale=False):
        """Test without augmentation."""
        lm_ids=img_metas["lm_index"]
        out=self.extract_feat(img,lm_ids)
        return out
    def aug_test(self, imgs, true_point, **kwargs):
        return self.simple_test(imgs[0], img_metas[0], **kwargs)

