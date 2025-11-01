# crop_from_json.py
import json
import numpy as np
from mmdet.datasets.builder import PIPELINES

from .show_crop_with_points import show_crop_with_points_single, show_single_from_results


def _rescale_voxel_coords_to_current(
    pts_xyz_orig: np.ndarray,
    affine_orig: np.ndarray,
    affine_curr: np.ndarray,) -> np.ndarray:
    """
    元画像(オリジナル)のvoxel座標 (x,y,z)_orig を、現在の画像のvoxel座標 (x',y',z')_curr に変換する。
    スケーリングだけでなく回転・平行移動・異方性スケールも含めて扱うため、
    TorchIOのaffine(4x4)を使ってワールド座標(mm)経由で写像する。

    前提:
      - affine_* は TorchIO Image の .affine (vol.image.affine.copy()) を想定
        これは [4,4] 行列で、voxel index座標 [x,y,z,1]^T → 世界座標(mm) [X,Y,Z,1]^T を与える変換
      - pts_xyz_orig は [N,3] の voxel index (x,y,z) in オリジナル画像

    手順:
      p_world = affine_orig @ [x,y,z,1]^T
      p_curr_voxel = inv(affine_curr) @ p_world

    戻り値:
      pts_zyx_curr : [N,3] (z,y,x)_curr
                     ※後段は [D,H,W] = [Z,Y,X] 前提なので並びを (z,y,x) に入れ替えて返す
    """
    pts = np.asarray(pts_xyz_orig, dtype=np.float32)            # [N,3] (x,y,z)_orig
    n = pts.shape[0]

    # 1. 同次座標に拡張 (x,y,z,1)
    pts_h = np.concatenate([pts, np.ones((n, 1), dtype=np.float32)], axis=1)  # [N,4]

    # 2. オリジナルvoxel -> world(mm)
    pts_world_h = (affine_orig @ pts_h.T).T        # [N,4]
    #    -> pts_world_h[:, :3] = (X,Y,Z) in mm

    # 3. world(mm) -> 現在のvoxel座標
    inv_affine_curr = np.linalg.inv(affine_curr).astype(np.float32)  # [4,4]
    pts_curr_h = (inv_affine_curr @ pts_world_h.T).T                 # [N,4]
    pts_curr_xyz = pts_curr_h[:, :3].astype(np.float32)              # [N,3] (x',y',z')_curr

    return pts_curr_xyz




import numpy as np

def _load_pred_points(json_path,lm_id):
    """
    json例:
    {
        "pred": {
            "M3": {
                "F-1": {
                    "point": [182,301,315],
                    "score": 0.86
                },
                "F-2": {...}
            },
            "M12": {...}
        }
    }

    複数候補がある場合は list になっている想定も許容する:
    "F-1": [
        {"point":[...],"score":...},
        {"point":[...],"score":...}
    ]
    """
    with open(json_path, 'r') as f:
        data = json.load(f)

    true_point=data["Objective(Key)"]
    mm_key=list(true_point.keys())[0]
    
    lm_entry = data["pred"]
    m_keys=lm_entry.keys()
    

    pts = []
    for kkk in m_keys:
        pts.append(lm_entry[kkk][lm_id]["point"])
    return np.array(pts, dtype=np.float32),np.array([true_point[mm_key][lm_id]], dtype=np.float32)  # [N,3] (z,y,x)



def _robust_center(points_xyz):
    """
    ランドマーク候補群 [N,3] から中心を1つ決める
    とりあえず voxel-wise median (外れ値に強い)
    """
    return np.median(points_xyz, axis=0).astype(np.float32)  # [3]

import numpy as np

def _sample_center_from_distribution(points_xyz,
                                     max_axis_offset= 30.0,
                                     max_tries= 100,
                                     rng = None):
    """
    ランドマーク候補群 [N,3] から確率分布を推定し，
    その分布から1サンプルを中心として返す。

    手順:
      1. まず平均で代表点を求める
      2. その周りの共分散行列を推定
      3. 多変量正規分布 N(mean, cov) から1点サンプリング
      4. サンプルの各軸が mean から ±max_axis_offset を超える場合は再サンプリング

    - N=1 のときはその点をそのまま返す
    - 共分散が特異になるのを防ぐために I*1e-4 を足して正則化
    - 再サンプルは max_tries 回まで。超えたらクリップして返す
    """
    rng = np.random if rng is None else rng

    pts = np.asarray(points_xyz, dtype=np.float32)  # [N,3]

    if pts.shape[0] == 1:
        return pts[0].astype(np.float32)  # [3]

    # 代表点: 平均
    mean = np.mean(pts, axis=0).astype(np.float32)  # [3]

    # 共分散推定
    diffs = pts - mean[None, :]                      # [N,3]
    cov = np.cov(diffs.T).astype(np.float32) if pts.shape[0] > 1 else np.eye(3, dtype=np.float32)

    # 数値安定化（正則化）
    cov = cov + 1e-4 * np.eye(3, dtype=np.float32)

    # コレスキー分解
    L = np.linalg.cholesky(cov)                      # [3,3]

    # サンプリング & バリデーション（各軸で ±max_axis_offset 以内）
    for _ in range(max_tries):
        z = rng.randn(3).astype(np.float32)          # [3]
        sample = mean + L @ z                        # [3] (z,y,x)
        if np.all(np.abs(sample - mean) < max_axis_offset):
            return sample.astype(np.float32)

    # フォールバック: クリップして返す
    sample = np.clip(sample, mean - max_axis_offset, mean + max_axis_offset)
    return sample.astype(np.float32)



# import numpy as np

# def _sample_center_from_distribution(points_xyz, p=0.95, shrink=0.1, clip_to_bbox=False, seed=None):
#     """
#     ランドマーク候補群 [N,3] から「外れすぎない」1サンプルを返す。
#     - 中央値を中心
#     - 共分散は少し球面へ縮約（shrinkage）
#     - 多変量正規の 95% 楕円体（既定）で半径打ち切り

#     引数:
#       p:   楕円体の信頼率（0.90/0.95/0.975/0.99 を想定、既定 0.95）
#       shrink: 共分散を球面へ縮約する係数（0～1, 既定 0.1）
#       clip_to_bbox: Trueなら各軸をデータのmin-maxでクリップ（最終安全網）
#       seed: 乱数シード（再現用）

#     返り値: [3] (z,y,x)
#     """
#     rng = np.random.default_rng(seed)

#     pts = np.asarray(points_xyz, dtype=np.float32)
#     if pts.ndim != 2 or pts.shape[1] != 3:
#         raise ValueError("points_xyz は [N,3] を想定しています")
#     N = pts.shape[0]
#     if N == 0:
#         raise ValueError("points_xyz は空にできません")
#     if N == 1:
#         return pts[0].astype(np.float32)

#     # robust center: median
#     center = np.mean(pts, axis=0).astype(np.float32)

#     # covariance around the median
#     diffs = pts - center[None, :]
#     cov = np.cov(diffs.T).astype(np.float32) if N > 1 else np.eye(3, dtype=np.float32)

#     # shrinkage toward spherical to avoid overly elongated covariance
#     tr = float(np.trace(cov))
#     if np.isfinite(tr) and tr > 0.0:
#         cov = (1.0 - shrink) * cov + shrink * (tr / 3.0) * np.eye(3, dtype=np.float32)

#     # regularize & Cholesky (強めに正定値化リトライ)
#     eps = 1e-4
#     for _ in range(5):
#         try:
#             L = np.linalg.cholesky(cov + eps * np.eye(3, dtype=np.float32))
#             break
#         except np.linalg.LinAlgError:
#             eps *= 10.0
#     else:
#         # 最後の手段
#         L = np.linalg.cholesky(cov + (eps + 1e-3) * np.eye(3, dtype=np.float32))

#     # ---- truncated sampling (Mahalanobis半径を制限) ----
#     # df=3 のカイ二乗分布の上側確率点
#     chi2_thresh_table = {0.90: 6.251, 0.95: 7.815, 0.975: 9.348, 0.99: 11.345}
#     max_r2 = float(chi2_thresh_table.get(p, 7.815))  # 既定は95%
#     z = rng.standard_normal(3, dtype=np.float32)
#     r2 = float(z @ z)
#     if r2 > max_r2:
#         # 拒否再サンプルの代わりに、半径を閾値まで縮める（1回で収束・確定）
#         z *= np.sqrt(max_r2 / r2).astype(np.float32)

#     sample = center + L @ z

#     if clip_to_bbox:
#         lo = pts.min(axis=0)
#         hi = pts.max(axis=0)
#         sample = np.minimum(np.maximum(sample, lo), hi)

#     return sample.astype(np.float32)


def _crop_cube(volume, center_xyz, patch_size=(64, 64, 64)):
    """
    volume: np.ndarray [D,H,W]
    center_xyz: [z,y,x] float
    patch_size: (pd,ph,pw)
    64x64x64を切り出し。端ならゼロ埋め。
    """
    D, H, W = volume.shape
    pd, ph, pw = patch_size
    rd, rh, rw = pd // 2, ph // 2, pw // 2

    cz, cy, cx = np.round(center_xyz).astype(int)

    z1, z2 = cz - rd, cz + rd
    y1, y2 = cy - rh, cy + rh
    x1, x2 = cx - rw, cx + rw

    # 画像外ならシフト
    shift_z_low = max(0 - z1, 0)
    shift_y_low = max(0 - y1, 0)
    shift_x_low = max(0 - x1, 0)

    shift_z_high = max(z2 - (D - 1), 0)
    shift_y_high = max(y2 - (H - 1), 0)
    shift_x_high = max(x2 - (W - 1), 0)

    z1 += -shift_z_high + shift_z_low
    z2 += -shift_z_high + shift_z_low
    y1 += -shift_y_high + shift_y_low
    y2 += -shift_y_high + shift_y_low
    x1 += -shift_x_high + shift_x_low
    x2 += -shift_x_high + shift_x_low

    # 最終クリップ
    z1 = max(z1, 0); z2 = min(z2, D - 1)
    y1 = max(y1, 0); y2 = min(y2, H - 1)
    x1 = max(x1, 0); x2 = min(x2, W - 1)

    patch = volume[z1:z2, y1:y2, x1:x2]

    # 足りなければpad
    pad_d = patch_size[0] - patch.shape[0]
    pad_h = patch_size[1] - patch.shape[1]
    pad_w = patch_size[2] - patch.shape[2]

    if pad_d > 0 or pad_h > 0 or pad_w > 0:
        patch = np.pad(
            patch,
            (
                (0, max(pad_d, 0)),
                (0, max(pad_h, 0)),
                (0, max(pad_w, 0)),
            ),
            mode="constant",
            constant_values=0,
        )

    return patch.astype(np.float32)  # (64,64,64)


import numpy as np
import torch
import torchio as tio
import copy


import numpy as np
import torch
import torchio as tio
import copy


import numpy as np
import torch
import torchio as tio
import copy


def crop_subject_cube(subject: tio.Subject,
                      center_xyz,
                      patch_size=(64, 64, 64)):
    """
    subject:
        data['subject'] (LoadTioImageで作ったやつ) を想定。
        subject['image'].data は torch.Tensor [C, X, Y, Z]

    center_xyz:
        [x, y, z] (float可)
        subject座標系での中心voxelインデックス。
        注意: TorchIOは [C, X, Y, Z] なので x→dim1, y→dim2, z→dim3

    patch_size:
        (px, py, pz) 取りたいサイズ(voxel数)
        つまり X方向px, Y方向py, Z方向pz

    戻り値:
        new_subject : クロップ＋パディング済みの新しいtio.Subject
                      各Imageは [C, px, py, pz] のテンソル＋更新済みaffine
        bbox_xyz    : (x1, x2, y1, y2, z1, z2)
                      これは元のsubject座標系(=元ボリュームのvoxel座標系)での
                      クロップ開始・終了インデックス（境界調整後）
                      順序は subject の軸順 (X,Y,Z) に合わせて返す
    """
    px, py, pz = patch_size
    rx, ry, rz = px // 2, py // 2, pz // 2

    # 中心を丸めてintに
    cx, cy, cz = np.round(np.asarray(center_xyz)).astype(int)

    # 元画像（基準は subject['image'] とする）
    main_img: tio.ScalarImage = subject['image']
    vol_t = main_img.data  # torch.Tensor [C, X, Y, Z]
    C, X, Y, Z = vol_t.shape

    # 初期のクロップ範囲
    x1, x2 = cx - rx, cx + rx
    y1, y2 = cy - ry, cy + ry
    z1, z2 = cz - rz, cz + rz

    # はみ出し補正（境界スライド）
    shift_x_low = max(0 - x1, 0)
    shift_y_low = max(0 - y1, 0)
    shift_z_low = max(0 - z1, 0)

    shift_x_high = max(x2 - (X - 1), 0)
    shift_y_high = max(y2 - (Y - 1), 0)
    shift_z_high = max(z2 - (Z - 1), 0)

    x1 += -shift_x_high + shift_x_low
    x2 += -shift_x_high + shift_x_low
    y1 += -shift_y_high + shift_y_low
    y2 += -shift_y_high + shift_y_low
    z1 += -shift_z_high + shift_z_low
    z2 += -shift_z_high + shift_z_low

    # 最終クリップ（安全側）
    x1 = max(x1, 0); x2 = min(x2, X - 1)
    y1 = max(y1, 0); y2 = min(y2, Y - 1)
    z1 = max(z1, 0); z2 = min(z2, Z - 1)

    # helper: 1つの Image (ScalarImage / LabelMapなど) を切り出してpad
    def crop_and_pad_image_tensor(img_tensor: torch.Tensor) -> torch.Tensor:
        """
        img_tensor: [C, X, Y, Z] torch.Tensor
        return:    [C, px, py, pz] torch.Tensor float32
        """
        arr = img_tensor.detach().cpu().numpy()  # [C,X,Y,Z]
        # スライス注意:
        # ここではもとの実装どおり end を inclusive っぽく扱ってたコードに合わせて
        # arr[:, x1:x2, ...] としてるが、
        # x2 は「含めたい終端インデックス」なので python スライス的には +1 必要。
        # ただ元実装はそのまま x2 でスライス→あとでpadで揃える設計だったので踏襲する。
        patch = arr[:, x1:x2, y1:y2, z1:z2]  # [C, dx, dy, dz]

        # padで最終 (px,py,pz) に揃える
        pad_x = px - patch.shape[1]
        pad_y = py - patch.shape[2]
        pad_z = pz - patch.shape[3]

        if pad_x > 0 or pad_y > 0 or pad_z > 0:
            patch = np.pad(
                patch,
                (
                    (0, 0),                 # C はpadしない
                    (0, max(pad_x, 0)),
                    (0, max(pad_y, 0)),
                    (0, max(pad_z, 0)),
                ),
                mode='constant',
                constant_values=0,
            )

        return torch.from_numpy(patch.astype(np.float32))  # [C,px,py,pz]

    # affine更新：
    # もとの affine は voxel[x,y,z,1]^T -> world(mm)
    # クロップ開始voxel = (x1,y1,z1) を新しい (0,0,0) にしたいので、
    # 新しい平行移動成分は world(x1,y1,z1) になる。
    orig_affine = main_img.affine.copy()  # (4,4)
    start_voxel_h = np.array([x1, y1, z1, 1], dtype=np.float32)
    new_origin_world = orig_affine @ start_voxel_h  # [4]
    new_affine = orig_affine.copy()
    new_affine[:3, 3] = new_origin_world[:3]

    # 新しいSubjectを構築
    new_subject_dict = {}
    for key, val in subject.items():
        if isinstance(val, tio.Image):
            cropped_tensor = crop_and_pad_image_tensor(val.data)  # [C,px,py,pz]
            img_cls = val.__class__  # ScalarImage / LabelMap 等
            new_subject_dict[key] = img_cls(
                tensor=cropped_tensor,
                affine=new_affine
            )
        else:
            new_subject_dict[key] = copy.deepcopy(val)

    new_subject = tio.Subject(new_subject_dict)

    # ここでbboxを subject の軸順 (X,Y,Z) に合わせて返す
    bbox_xyz = (x1, x2, y1, y2, z1, z2)

    return new_subject, bbox_xyz



    

# def _make_prior_map(patch_shape, pts_global_xyz, crop_start_xyz, sigma_vox=3.0):
#     """
#     予測点群をガウスで足し合わせたPriorマップ(64,64,64)を作る。

#     - patch_shape: (D,H,W) 例 (64,64,64)
#     - pts_global_xyz: 全体volume座標系での点群 [N,3] (z,y,x)
#     - crop_start_xyz: クロップ開始位置 (z1,y1,x1) in volume coords
#                       -> これを引いてパッチ内ローカル座標に変換
#     - sigma_vox: ガウスのσ[voxel]

#     手順:
#       1. 各点をパッチ座標系に変換: p_local = p_global - crop_start
#       2. 各点ごとに 3Dガウスを生成して加算
#       3. maxで正規化して [0,1] にスケール
#     """
#     D, H, W = patch_shape
#     z1, y1, x1 = crop_start_xyz

#     # パッチ内座標へ
#     pts_local = pts_global_xyz - np.array([z1, y1, x1], dtype=np.float32)[None, :]

#     zz, yy, xx = np.meshgrid(
#         np.arange(D, dtype=np.float32),
#         np.arange(H, dtype=np.float32),
#         np.arange(W, dtype=np.float32),
#         indexing='ij'
#     )

#     prior = np.zeros((D, H, W), dtype=np.float32)

#     for p in pts_local:
#         pz, py, px = p  # [z,y,x] in patch coords (float)
#         dz = (zz - pz) / sigma_vox
#         dy = (yy - py) / sigma_vox
#         dx = (xx - px) / sigma_vox
#         g = np.exp(-0.5 * (dz * dz + dy * dy + dx * dx))
#         prior += g

#     m = prior.max()
#     if m > 0:
#         prior = prior / m

#     return prior.astype(np.float32)  # (64,64,64)

def _make_prior_map(
    patch_shape,
    pts_global_xyz,
    crop_start_xyz,
    sigma_vox=3.0,
    to_torch=False,
    device=None,
):
    """
    予測ランドマーク点群から TorchIO subject と同じ軸順 (X,Y,Z) で
    ガウス混合の Prior マップを作る。

    引数:
      patch_shape    : (px, py, pz)
                       クロップ後パッチの空間サイズ
                       (= cropped_subject['image'].data.shape[1:4])
                       X=px, Y=py, Z=pz
      pts_global_xyz : [N,3] (x,y,z) in 元の subject 全体のvoxel座標系
                       例: 推定ランドマークの位置 (crop前)
      crop_start_xyz : (x1, y1, z1)
                       今回のクロップ開始位置 (global voxel座標での左上手前 corner)
                       → これを引いてパッチ内ローカル座標に変換する
      sigma_vox      : ガウスのσ [voxel]
      to_torch       : Trueなら torch.Tensor を返す
      device         : to_torch=True のときに .to(device) したい場合に指定

    戻り値:
      prior_map : shape [1, px, py, pz]
                  チャネル1枚のpriorを返すので、そのまま
                  cropped_subject['image'].data (形状[C,px,py,pz]) と
                  channel方向でconcatできる
    """
    import numpy as np
    import torch
    print(patch_shape)
    px, py, pz = patch_shape
    x1, y1, z1 = crop_start_xyz

    # パッチ内ローカル座標に変換:
    # p_local = p_global - crop_start
    pts_local = np.asarray(pts_global_xyz, dtype=np.float32) - np.array(
        [x1, y1, z1], dtype=np.float32
    )[None, :]  # [N,3] (x_local, y_local, z_local)

    # メッシュグリッドを subject と同じ軸順 (X,Y,Z) = (x,y,z) で作る
    xx, yy, zz = np.meshgrid(
        np.arange(px, dtype=np.float32),
        np.arange(py, dtype=np.float32),
        np.arange(pz, dtype=np.float32),
        indexing='ij',  # -> xx.shape = (px,py,pz)
    )

    prior = np.zeros((px, py, pz), dtype=np.float32)

    for p in pts_local:
        px_loc, py_loc, pz_loc = p  # (x_local, y_local, z_local)
        dx = (xx - px_loc) / sigma_vox
        dy = (yy - py_loc) / sigma_vox
        dz = (zz - pz_loc) / sigma_vox
        g = np.exp(-0.5 * (dx * dx + dy * dy + dz * dz))  # (px,py,pz)
        prior += g

    # 正規化して [0,1]
    m = prior.max()
    if m > 0:
        prior = prior / m

    # [1, px, py, pz] にしてチャネル次元を追加
    prior = prior[None, ...].astype(np.float32)

    if to_torch:
        prior_t = torch.from_numpy(prior)
        if device is not None:
            prior_t = prior_t.to(device)
        return prior_t

    return prior  # np.ndarray [1, px, py, pz]

import copy
import torch
import torchio as tio
import numpy as np


def merge_prior_into_subject(
    cropped_subject: tio.Subject,
    prior_map_np: np.ndarray,
    image_key: str = 'image',
) -> tio.Subject:
    """
    cropped_subject:
        crop_subject_cube(...) などで得たクロップ済みの tio.Subject
        cropped_subject[image_key].data: torch.Tensor [C, px, py, pz]

    prior_map_np:
        numpy.ndarray [1, px, py, pz]
        _make_prior_map(...) の出力を想定（正規化済みの1chガウスマップ）

    image_key:
        差し替えたい画像フィールドのキー。普通は 'image'

    戻り値:
        new_subject: tio.Subject
            - 元の subject と同じキーを持つ
            - ただし image_key の中身だけ、
              [C+1, px, py, pz] (元画像チャネル + priorチャネル) に置き換え済み
            - affine は元の image_key の affine を引き継ぐ
    """

    # 元画像 (クロップ済み) を取得
    base_img: tio.ScalarImage = cropped_subject[image_key]
    base_tensor = base_img.data            # torch.Tensor [C, px, py, pz]
    affine = base_img.affine.copy()        # (4,4)

    # prior を torch.Tensor に変換し、dtype/device を合わせる
    prior_t = torch.from_numpy(prior_map_np)            # [1, px, py, pz], float32想定
    prior_t = prior_t.to(dtype=base_tensor.dtype,
                         device=base_tensor.device)

    # 空間サイズが一致しているか確認
    if prior_t.shape[1:] != base_tensor.shape[1:]:
        raise ValueError(
            f"prior map spatial shape {prior_t.shape[1:]} "
            f"!= image spatial shape {base_tensor.shape[1:]}"
        )

    # チャネル方向(dim=0)で連結 → [C+1, px, py, pz]
    stacked_tensor = torch.cat([base_tensor, prior_t], dim=0)

    # 連結後テンソルで新しい ScalarImage を作る
    stacked_img = tio.ScalarImage(
        tensor=stacked_tensor,
        affine=affine
    )

    # Subject全体を再構築：
    # - image_key は差し替え
    # - それ以外 (座標マップとか labels_map とかメタ情報) は deepcopy でコピー
    new_subject_dict = {}
    for k, v in cropped_subject.items():
        if k == image_key:
            new_subject_dict[k] = stacked_img
        else:
            new_subject_dict[k] = copy.deepcopy(v)

    new_subject = tio.Subject(new_subject_dict)
    return new_subject

num_crop=0
@PIPELINES.register_module()
class CropFromJSON(object):
    """
    mmcv/mmdet用Pipeline Transform (results -> results)

    前提:
      results['img']      : tio.subject(H,W,D)
      results['lm_id']    : str (例 "F-1")
      results['json_path']: str (例 "point_data.json")

    出力:
      results['img']         = クロップ済み(64,64,64)
      results['crop_center'] = 中心(xyz)
      results['img_shape']   = (64,64,64)
    """

    def __init__(self,
                 patch_size=(64, 64, 64),sigma_vox=1,center_mode="distribution"):
        self.patch_size = patch_size
        self.center_mode=center_mode
        self.sigma_vox=sigma_vox
    def __call__(self, results):
        vol = results['subject']
        lm_id = results['lm_id']
        json_path = results['json_path']
        org_affine= results['orig_affine']
        curr_affine=vol["image"].affine.copy()
        
        # pred座標群をJSONから取得
        pts_xyz,true_pts_xyz = _load_pred_points(json_path,lm_id)  # [N,3]
        
        # print("予測中心点平均:",np.mean(pts_xyz,axis=0), flush=True)
        # print("真実の中心点:",true_pts_xyz, flush=True)

        # print("初期affine:",org_affine, flush=True)
        # print("現在affine:",curr_affine, flush=True)
        
        
        #画像自体はまだ　xyz系である（GenerateMetaInfo）で順番が入れ替わる
        pts_xyz = _rescale_voxel_coords_to_current(pts_xyz,
                                         org_affine,
                                         curr_affine)
        
        true_pts_xyz = _rescale_voxel_coords_to_current(true_pts_xyz,
                                         org_affine,
                                         curr_affine)
        # print("座標変換後ー予測中心点平均:",np.mean(pts_xyz,axis=0), flush=True)
        # print("座標変換後ー真実の中心点:",true_pts_xyz, flush=True)
        # ロバスト中心 (median)
        if self.center_mode=="distribution":
            center_xyz = _sample_center_from_distribution(pts_xyz)  # [3]
        else:
            center_xyz = _robust_center(pts_xyz)  # [3]
        # print(f"データpath{json_path},データポイント{lm_id}", flush=True)
        # print("サンプリングした中心点:",center_xyz, flush=True)
        diff=true_pts_xyz-center_xyz
        #print("diff = ",diff)
        # クロップ
        #crop = _crop_cube(vol, center_xyz, self.patch_size)  # (64,64,64)
        crop, (x1, x2, y1, y2, z1, z2) = crop_subject_cube(
            vol,
            center_xyz,
            self.patch_size
        )
        #print("crop shape is ",crop.shape)        
        # 4) Priorマップ生成（ガウス混合）
        prior_map = _make_prior_map(
            patch_shape=self.patch_size,
            pts_global_xyz=pts_xyz,                  # volume座標系
            crop_start_xyz=(x1, y1, z1),             # クロップ開始位置
            sigma_vox=self.sigma_vox
        )  # (64,64,64)
        
        # 5) 画像とpriorをconcat (C,D,H,W) で返す
        #   ch0 = intensity, ch1 = prior
        img_2ch_t=merge_prior_into_subject(crop,prior_map)
        print("true point cood_my calc = ",np.array([32,32,32])+diff[0],flush=True)
        print("true point cood org calc = ",torch.from_numpy(true_pts_xyz[0]-np.array([x1,y1,z1])),flush=True)
        
        # img_2ch = np.stack([crop_img_data, prior_map], axis=0).astype(np.float32)
        # tio_2ch=crop.copy()
        # tio_2ch.data=img_2ch
        # mmcv/mmdet流にresultsを更新
        results['crop_img'] = crop
        results['subject'] = img_2ch_t
        results['org_true_point']=true_pts_xyz
        results['true_point'] = torch.from_numpy(np.array([32,32,32])+diff[0])
        results['crop_center'] = center_xyz.astype(np.float32)
        results['img_shape'] = crop.shape  # (64,64,64)
        global num_crop
        # 直接渡す
        show_crop_with_points_single(
            crop["image"].data[0], results['true_point'], center_xyz,
            anchor="true",              # "true" / "center" / "middle"
            point_size=320, linewidth=2.0, alpha=0.95,
            title="My case (single image)",
            save_path=f"/Volumes/csbdeep18/A_Shota_nak/CT_seg/self-supervised-anatomical-embedding-v2/Refine_UNet/sample_crop_img/my_single_{num_crop}.png"   # 保存したい場合
        )
        num_crop+=1
        return results

    def __repr__(self):
        return f"{self.__class__.__name__}(patch_size={self.patch_size})"
