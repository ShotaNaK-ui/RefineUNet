# mmcv/mmdet ベース 3Dランドマーク精密化パイプライン：実装チェックリスト

> **目的**  
> - 既存の **SAM の One-Shot 予測点**を利用し、**0.5mm 等方・64×64×64** の ROI を **ロバスト集約＋不確実性ジッタ** でクロップ。  
> - **軽量 3D ヒートマップモデル**（改良版 `TinyRefineUNet3D`）を **mmcv/mmdet** の学習基盤で学習・推論。  
> - **少量データ**（9 症例 × 50 landmarks）でも安定する設計。

---

## 0. プロジェクト雛形

- [ ] `landmark_refine/` パッケージを作成  
  ```text
  landmark_refine/
  ├─ configs/
  │   └─ refine_unet3d.py
  ├─ datasets/
  │   ├─ __init__.py
  │   ├─ landmark_dataset_3d.py
  │   └─ pipelines/
  │       ├─ robust_crop.py
  │       ├─ resample_spacing.py
  │       └─ gaussian_prior.py
  ├─ models/
  │   ├─ __init__.py
  │   ├─ refine_unet3d.py      # TinyRefineUNet3D（mmcv登録）
  │   └─ losses.py             # Heatmap + SoftArgmax + Consistency
  ├─ tools/
  │   ├─ train.py              # mmdetのtrainを拡張/流用
  │   ├─ test.py               # 評価スクリプト
  │   └─ infer.py              # 推論（ROI生成→座標出力）
  ├─ data/                     # データルート（シンボリックリンクでもOK）
  └─ README.md
  ```
- [ ] `mmcv`, `mmdet`（必要なら `mmengine`）のセットアップ。`requirements.txt` 整備  
- [ ] 医用 3D IO に `nibabel` or `SimpleITK` を採用  
- [ ] `python -m landmark_refine.tools.train` が空パイプラインで起動することを確認

---

## 1. データ前提と入出力フォーマット

- [ ] **前提**：SAM 学習は完了済みで、(症例ID, ランドマークID) ごとに **8 予測点**（One-Shot 推論）が JSON/CSV で保存済み  
- [ ] **GT**：各症例 × 各ランドマークの **真値座標（mm or voxel）** が存在  
- [ ] **ボリューム**：CT 等の 3D ボリューム（NIfTI / MHA / NPY など）  
- [ ] すべての I/O 仕様を `README.md` と `configs/refine_unet3d.py` に明文化

---

## 2. 等方 Resample（0.5, 0.5, 0.5）

- [ ] `datasets/pipelines/resample_spacing.py` を実装  
  - 入力：3D ボリューム（画像 + アフィン）  
  - 出力：**0.5mm 等方**に resample 済み ndarray  
  - オプション：線形補間、薄い Z にも対応  
- [ ] 任意症例で `spacing=(0.5,0.5,0.5)` の ndarray が得られることを確認

---

## 3. 予測点のロバスト集約 & 不確実性推定

- [ ] `datasets/pipelines/robust_crop.py` を実装  
  - 入力：8 予測点 `{p_i}`、パッチ `64×64×64`、voxel サイズ `0.5mm`
  - **ロバスト中心** `c*`：幾何学的中央値 / Huber 平均 / RANSAC で外れ排除  
  - **分散/共分散** `Σ` 推定、外れ度（Mahalanobis 距離等）算出  
  - **クロップ**：
    - 1枚は `c*` 中心（確実枠）  
    - 残り `K=1〜2` は `ε ~ Truncated 𝒩(0, αΣ)`（例 α=0.3）で軽ジッタ  
    - **トランケート**：ROI 外に GT が出ないよう `r/2`（`r=32 voxel`）で打切り  
- [ ] 各 (症例, LM) から **1〜3 枚/ep** の 64³ パッチが得られる

---

## 4. 予測点からの「ガウス混合 Prior マップ」生成

- [ ] `datasets/pipelines/gaussian_prior.py` を実装  
  - ROI 内の 8 予測点 `{p_i}` に小ガウスを置き、
    `H(x) = Σ w_i 𝒩(p_i, σ)` の 1ch マップ生成（例 σ=4〜6 voxel）  
  - 重み `w_i ∝ exp(−d_i² / 2τ²)`（`d_i=||p_i−c*||`、`τ` はパッチ半径/2）  
  - 画像 1ch と Prior 1ch を **concat → 2ch 入力** とする

---

## 5. Dataset 実装（mmcv/mmdet 互換）

- [ ] `datasets/landmark_dataset_3d.py` を `@DATASETS.register_module()` で登録  
- [ ] `__getitem__`：
  1) ボリューム読込 → 等方 resample  
  2) 8 予測点 → ロバスト集約/ジッタ → 64³ クロップ  
  3) Prior 生成 & 画像と concat（2ch）  
  4) **GT ヒートマップ**（3D ガウス、σ可変）と **GT 座標**（voxel/mm）を生成  
- [ ] **クロップ間一貫性**のため、同一症例・同一 LM の別パッチを同ミニバッチへ入れるオプション

---

## 6. モデル登録（軽量 3D U-Net 改良）

- [ ] `models/refine_unet3d.py` を `@MODELS.register_module()` で登録  
- [ ] 改良点：
  - [ ] 入力 **2ch（画像 + Prior）** を受け付ける  
  - [ ] `lm_id` 埋め込み（`Embedding→Linear→1ch`）を **オプション**化（Ablation 用）  
  - [ ] 出力 **1ch ヒートマップ**（Sigmoid は損失側で）  
  - [ ] `base_ch=8` デフォ、DSConv 維持（軽量）  
  - [ ] `forward_train` / `simple_test` を実装し、mmdet のフローで学習/推論可能にする

---

## 7. 損失：Heatmap + SoftArgmax 座標 + 一貫性

- [ ] `models/losses.py` を実装  
  - [ ] **Heatmap Loss**：MSE or Focal（GaussGT）  
  - [ ] **SoftArgmax3D** で連続座標を推定  
  - [ ] **Coord L1 Loss**：SoftArgmax 座標 vs GT 座標（mm or voxel）  
  - [ ] **Consistency Loss（任意）**：同一症例・同一 LM の **別クロップ**間でワールド座標一致（L2）  
- [ ] 合成：`L = λ_hm * L_hm + λ_coord * L_coord + λ_cons * L_cons`  
  - 例：`λ_hm=1.0, λ_coord=0.5, λ_cons=0.2`（要調整）

---

## 8. Config（学習設定）

- [ ] `configs/refine_unet3d.py` を用意  
  - **Data**：train/val/test の Dataset & Pipeline  
  - **Loader**：`samples_per_gpu=1〜2`、`workers_per_gpu` は環境依存  
  - **Model**：`type='TinyRefineUNet3D'`、`base_ch=8`、`use_lm_id=True/False`  
  - **Losses**：前節の λ を設定  
  - **Optimizer**：AdamW（`lr=3e-4, weight_decay=1e-2`）  
  - **Scheduler**：Cosine + warmup  
  - **Train**：`runner`, `max_epochs`, `checkpoint_interval`, `log_config`  
  - **Augs（カリキュラム）**：
    - 序盤：GT σ 大（例 6） & K=1（c* のみ）  
    - 中盤〜：GT σ 縮小（例 3〜4） & K=2〜3（軽ジッタ）

---

## 9. 学習スクリプト

- [ ] `tools/train.py`：mmdet の `train_detector` 相当を流用/参考に **単一出力回帰** で動作  
- [ ] **勾配監視**：`grad_clip`、NaN チェック  
- [ ] **LOSO CV（9-fold）**：config で fold 切り替え

---

## 10. 評価指標 & 可視化

- [ ] `tools/test.py`  
  - [ ] **座標誤差（mm）**：`||pred−GT||` の L2 / 各軸 L1  
  - [ ] **Hit@τ**：3mm / 5mm 以内の命中率  
  - [ ] **可視化**：任意スライスにヒートマップ最大位置 overlay  
- [ ] fold ごとの平均と各ランドマーク別の集計を CSV/JSON で保存

---

## 11. 推論パイプライン

- [ ] `tools/infer.py`  
  - 入力：症例ボリューム + SAM の 8 予測点  
  - 処理：0.5mm resample → ロバスト中心 → (K=2〜3) クロップ → Prior 生成 → モデル推論  
  - 復元：SoftArgmax 座標を **ワールド座標** へ逆変換  
  - オプション：K 枚の推論座標を **ロバスト集約** して最終出力

---

## 12. 効率・メモリ最適化（少量データ向け）

- [ ] モデル：`base_ch=8`（Ablation 用に `16` も）  
- [ ] AMP（Mixed Precision）有効化  
- [ ] Data：`pin_memory` と `prefetch`  
- [ ] Checkpoint：best（Hit@3mm）と last を保存  

---

## 13. ユニットテスト（最低限）

- [ ] I/O：1 症例の読込・resample・クロップの **形状/座標整合**  
- [ ] モデル：`forward()` と `loss()` が NaN を出さない  
- [ ] SoftArgmax：人工 GaussGT で **誤差 < 0.5 voxel**  
- [ ] 一貫性損失：同一症例・別クロップで **減少傾向** を確認  

---

## 14. アブレーション計画（任意）

- [ ] Prior あり / なし  
- [ ] K=1 vs 2〜3（ジッタ）  
- [ ] `use_lm_id` True / False  
- [ ] GT σ（大→小のカリキュラム）  
- [ ] `base_ch=8` vs `16`  

---

## 15. ドキュメント整備

- [ ] `README.md`：セットアップ、データ配置、学習・推論コマンド、メトリクス解説  
- [ ] `configs/refine_unet3d.py`：主要ハイパラにコメント  
- [ ] `CHANGELOG.md`：Ablation/修正履歴  

---

## 付録：実装メモ（ポイント）

- [ ] **クロップ安全策**：GT がパッチ外に出たら **再サンプリング**  
- [ ] **Z が薄い** データは resample 前に **clamp / denoise**  
- [ ] **ラベル単位の重み**：難易度の高い landmark には `λ_coord` を強めるオプション  
- [ ] **TTA**：左右/前後フリップ平均化（臓器対称性に注意）

---

## 最小ゴール

- [ ] `K=1（c* のみ） + Prior あり` で学習 → **Hit@3mm** をまず安定化  
- [ ] 次に `K=2〜3（軽ジッタ）` と **Consistency Loss** を有効化して汎化を向上  

---

### 参考コマンド（例）

```bash
# 学習（fold=0 の例）
python -m landmark_refine.tools.train \
  configs/refine_unet3d.py \
  --cfg-options data.train.fold=0

# 推論
python -m landmark_refine.tools.infer \
  --img data/case_001.nii.gz \
  --preds data/case_001_sam_preds.json \
  --out runs/case_001_landmarks.json

# 評価
python -m landmark_refine.tools.test \
  configs/refine_unet3d.py \
  --checkpoint work_dirs/refine_unet3d/best.pth
```
