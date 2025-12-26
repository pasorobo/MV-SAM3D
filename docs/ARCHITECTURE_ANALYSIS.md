# MV-SAM3D プロジェクト アーキテクチャ分析

> **分析日**: 2025-12-26
> **対象バージョン**: commit 65b6a3e

---

## 目次

1. [プロジェクト概要](#1-プロジェクト概要)
2. [ディレクトリ構造](#2-ディレクトリ構造)
3. [システムアーキテクチャ](#3-システムアーキテクチャ)
4. [コアエンジン](#4-コアエンジン)
5. [データフロー](#5-データフロー)
6. [入出力仕様](#6-入出力仕様)
7. [設定パラメータ](#7-設定パラメータ)
8. [制限事項と依存関係](#8-制限事項と依存関係)
9. [主要クラス・関数リファレンス](#9-主要クラス関数リファレンス)

---

## 1. プロジェクト概要

### 1.1 目的

MV-SAM3Dは、**マルチビュー画像から3Dオブジェクトを再構成**するシステムです。Meta/FacebookのSAM 3D Objectsをベースに、複数視点からの適応型融合機能を拡張しています。

### 1.2 主要機能

| 機能 | 説明 |
|------|------|
| **適応型マルチビュー融合** | 信頼度ベースの重み付けによる複数視点の統合 |
| **2段階生成パイプライン** | Stage1（形状）→ Stage2（テクスチャ）の順次生成 |
| **複数3D表現出力** | Gaussian Splatting、メッシュ、NeRFに対応 |
| **エントロピーベース重み付け** | アテンションエントロピーによる不確実性の定量化 |
| **可視性ベース重み付け** | DDAレイトレーシングによる自己オクルージョン検出 |

### 1.3 技術スタック

```
フレームワーク: PyTorch 2.5.1 + CUDA 12.1
3D処理: PyTorch3D, Kaolin, Open3D, trimesh
生成モデル: Flow Matching + Diffusion Transformer (DIT)
条件付け: DINO v2 Vision Encoder
設定管理: Hydra
```

---

## 2. ディレクトリ構造

```
MV-SAM3D/
├── run_inference.py              # 基本推論スクリプト
├── run_inference_weighted.py     # 重み付き推論スクリプト（推奨）
├── demo.py                       # デモスクリプト
│
├── sam3d_objects/                # メインパッケージ (113 Pythonファイル)
│   ├── config/                   # 設定管理
│   ├── data/                     # データ処理パイプライン
│   │   ├── dataset/
│   │   │   └── tdfy/            # データセット処理モジュール
│   │   │       ├── img_and_mask_transforms.py
│   │   │       ├── img_processing.py
│   │   │       ├── preprocessor.py
│   │   │       ├── pose_target.py
│   │   │       └── transforms_3d.py
│   │   └── utils.py
│   │
│   ├── model/                    # モデル定義
│   │   ├── backbone/
│   │   │   ├── dit/             # DINO統合
│   │   │   │   └── embedder/dino.py
│   │   │   ├── generator/       # Flow Matching生成器
│   │   │   │   └── flow_matching/model.py
│   │   │   └── tdfy_dit/        # Diffusion Transformer
│   │   │       ├── models/      # VAE、Flow モデル
│   │   │       ├── modules/     # Transformer モジュール
│   │   │       ├── renderers/   # レンダリングエンジン
│   │   │       └── representations/  # 3D表現
│   │   ├── layers/              # ニューラルネットワークレイヤー
│   │   └── io.py                # モデルI/O
│   │
│   ├── pipeline/                 # 推論パイプライン
│   │   ├── inference_pipeline.py          # メインパイプライン
│   │   ├── inference_pipeline_pointmap.py # Pointmap統合
│   │   ├── multi_view_weighted.py         # 重み付き融合
│   │   ├── multi_view_utils.py
│   │   ├── preprocess_utils.py
│   │   ├── inference_utils.py
│   │   └── depth_models/        # 深度推定 (MoGe)
│   │
│   └── utils/                    # ユーティリティ
│       ├── latent_weighting.py           # 潜在空間重み付け
│       ├── cross_attention_logger.py     # アテンション取得
│       └── coordinate_transforms.py      # 座標変換
│
├── notebook/                     # Jupyter/推論スクリプト
│   ├── inference.py             # Inferenceクラス
│   ├── load_images_and_masks.py # データ読み込み
│   └── mesh_alignment.py        # メッシュアライメント
│
├── scripts/                      # ユーティリティスクリプト
│   └── run_da3.py               # Depth Anything 3実行
│
├── data/                         # サンプルデータ
│   ├── example/
│   ├── black_cup/
│   ├── colgate/
│   └── drug/
│
├── environments/                 # 環境設定
│   └── default.yml              # Conda環境 (CUDA 12.1)
│
├── doc/                          # 既存ドキュメント
├── docs/                         # 分析ドキュメント（本ファイル）
└── patching/                     # Hydraパッチ
```

---

## 3. システムアーキテクチャ

### 3.1 全体アーキテクチャ図

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        MV-SAM3D システム全体図                           │
└─────────────────────────────────────────────────────────────────────────┘

                    ┌──────────────────────────────────┐
                    │       入力: マルチビュー画像       │
                    │     + マスク + Pointmap(任意)     │
                    └──────────────┬───────────────────┘
                                   │
                    ┌──────────────▼───────────────────┐
                    │         前処理パイプライン         │
                    │  ・正規化・リサイズ・クロップ      │
                    │  ・SSI Pointmap正規化             │
                    └──────────────┬───────────────────┘
                                   │
          ┌────────────────────────┼────────────────────────┐
          │                        │                        │
          ▼                        ▼                        ▼
    ┌───────────┐           ┌───────────┐           ┌───────────┐
    │  View 0   │           │  View 1   │    ...    │  View N   │
    │ Embedding │           │ Embedding │           │ Embedding │
    └─────┬─────┘           └─────┬─────┘           └─────┬─────┘
          │                        │                        │
          └────────────────────────┼────────────────────────┘
                                   │
                    ┌──────────────▼───────────────────┐
                    │     Stage 1: Sparse Structure     │
                    │      (Flow Matching + DIT)        │
                    │   ・3D形状の基礎構造を生成         │
                    │   ・エントロピーベース重み付け     │
                    └──────────────┬───────────────────┘
                                   │
                         Sparse Tensor (N点, F次元)
                                   │
                    ┌──────────────▼───────────────────┐
                    │    Stage 2: Structured Latent     │
                    │      (Flow Matching + DIT)        │
                    │   ・テクスチャ/外観の詳細化        │
                    │   ・可視性/エントロピー重み付け    │
                    └──────────────┬───────────────────┘
                                   │
                    ┌──────────────▼───────────────────┐
                    │           デコーダー群            │
                    ├──────────────────────────────────┤
                    │  ┌─────────┐ ┌─────────┐ ┌─────┐ │
                    │  │Gaussian │ │  Mesh   │ │NeRF │ │
                    │  │Splatting│ │FlexiCube│ │     │ │
                    │  └────┬────┘ └────┬────┘ └──┬──┘ │
                    └───────┼───────────┼─────────┼────┘
                            │           │         │
                            ▼           ▼         ▼
                    ┌─────────────────────────────────┐
                    │            出力形式              │
                    │  ・result.glb (メッシュ)         │
                    │  ・result.ply (点群)             │
                    │  ・params.npz (パラメータ)       │
                    └─────────────────────────────────┘
```

### 3.2 2段階生成パイプライン

| 段階 | 名称 | 目的 | 出力 |
|------|------|------|------|
| **Stage 1** | Sparse Structure (SS) | 3D形状の基礎構造生成 | SparseTensor (N, 4) 座標 |
| **Stage 2** | Structured Latent (SLAT) | テクスチャ・外観の詳細化 | SparseTensor (N, 8) 特徴 |

### 3.3 マルチビュー融合戦略

```
┌─────────────────────────────────────────────────────────────┐
│                  マルチビュー融合モード                       │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  1. Stochastic Mode（確率的）                               │
│     ・各ステップでランダムにビューを選択                     │
│     ・Step t: View (t % N) を使用                           │
│                                                             │
│  2. Multidiffusion Mode（デフォルト・推奨）                 │
│     ・全ステップで全ビューを融合                             │
│     ・2パス方式:                                            │
│       Pass 1: ウォームアップ（アテンション収集）             │
│       Pass 2: 重み付き融合                                  │
│                                                             │
│  重み付け戦略:                                              │
│  ┌─────────────┬────────────────────────────────────────┐  │
│  │ entropy     │ アテンションエントロピーで信頼度を測定   │  │
│  │ visibility  │ DDAレイトレーシングで可視性を判定       │  │
│  │ mixed       │ entropy + visibility の組み合わせ       │  │
│  └─────────────┴────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
```

---

## 4. コアエンジン

### 4.1 Flow Matching 生成器

**ファイル**: `sam3d_objects/model/backbone/generator/flow_matching/model.py`

```python
class FlowMatching:
    """条件付きFlow Matchingによる潜在変数生成"""

    def __init__(self):
        self.reverse_fn = DIT()           # Diffusion Transformer
        self.solver_method = "euler"       # ODE求解法
        self.inference_steps = 100         # 推論ステップ数
        self.loss_fn = MSELoss()          # 損失関数

    def loss(self, x1, *conditionals):
        """学習時の損失計算"""
        t = self._generate_t(x1)           # 時間サンプリング（対数正規分布）
        x0 = self._generate_x0(x1)         # 初期ノイズ
        x_t = (1-t)*x0 + t*x1              # 中間状態の補間
        target = x1 - (1-sigma_min)*x0     # ターゲット
        prediction = self.reverse_fn(x_t, t, *conditionals)
        return MSE(prediction, target)

    def sample(self, shape, device, *conditionals):
        """推論時のサンプリング"""
        # ODE求解でx_0からx_1へ遷移
        ...
```

### 4.2 Diffusion Transformer (DIT)

**ファイル**: `sam3d_objects/model/backbone/tdfy_dit/modules/`

```
DITアーキテクチャ:
├── Attention機構
│   ├── Full Attention
│   ├── Sparse Attention (Windowed)
│   └── Serialized Attention
│
├── Transformer Blocks
│   ├── Modulated Transformer Block (AdaLN)
│   └── Cross Attention Block
│
├── Sparse操作
│   ├── Sparse Conv3d (spconv)
│   ├── Sparse Linear
│   └── Sparse Normalization
│
└── 位置エンコーディング
    ├── APE (Absolute Positional Encoding)
    └── RoPE (Rotary Positional Encoding)
```

### 4.3 条件付けメカニズム

**DINO v2 Vision Encoder**

```python
# sam3d_objects/model/backbone/dit/embedder/dino.py
class Dino:
    """DINO v2による画像埋め込み"""

    def forward(self, image):
        # 入力: (B, C, H, W)
        # 出力: (B, N_patches, 768)
        features = self.dino_model(image)
        return features  # DITの条件付け入力
```

### 4.4 3D表現デコーダー

| デコーダー | ファイル | 出力形式 |
|------------|----------|----------|
| **Gaussian Splatting** | `decoder_gs.py` | PLY (点群 + 属性) |
| **Mesh (FlexiCubes)** | `decoder_mesh.py` | GLB (三角形メッシュ) |
| **Radiance Field** | `decoder_rf.py` | NeRF表現 |

**Gaussian Splatting属性:**
```python
GaussianModel:
    _xyz: (N, 3)        # 3D位置
    _features_dc: (N, 1, 3)  # DC色成分
    _scaling: (N, 3)    # スケール（ログ空間）
    _rotation: (N, 4)   # 四元数回転
    _opacity: (N, 1)    # 不透明度（シグモイド）
```

### 4.5 重み付けシステム

**ファイル**: `sam3d_objects/utils/latent_weighting.py`

```python
# 信頼度因子
class ConfidenceFactors:
    entropy_confidence: torch.Tensor   # エントロピーベース信頼度
    patch_mass: torch.Tensor           # パッチ注意度
    raw_entropy: torch.Tensor          # 未処理エントロピー

# 重み付け設定
class WeightingConfig:
    source: str          # "entropy" | "visibility" | "mixed"
    alpha: float         # softmax温度（デフォルト: 30.0）
    layer: int           # アテンション層
    step: int            # diffusionステップ

# 重み計算
def compute_entropy_weights(attention_maps, alpha=30.0):
    """
    attention_maps: (num_views, L_query, L_context)

    1. 各視点のエントロピーを計算
       entropy = -Σ(p * log(p))

    2. 低エントロピー = 高信頼度
       weights = softmax(-entropy * alpha)

    Returns: (num_views, L_query)
    """
```

---

## 5. データフロー

### 5.1 データパイプライン全体図

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         データフロー詳細図                               │
└─────────────────────────────────────────────────────────────────────────┘

[入力層]
    │
    │  マルチビュー画像 + マスク + Pointmap(任意)
    │
    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  データ読み込み (notebook/load_images_and_masks.py)                      │
│  ├─ load_images_and_masks(): 構造1 (xxxx.png + xxxx_mask.png)           │
│  └─ load_images_and_masks_from_path(): 構造2 (images/ + mask_folder/)  │
└────────────────────────────────┬────────────────────────────────────────┘
                                 │
                                 │ List[np.ndarray] (H, W, 4) uint8
                                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  前処理 (sam3d_objects/pipeline/preprocess_utils.py)                    │
│  ├─ pad_to_square_centered(): 正方形パディング                          │
│  ├─ crop_around_mask_with_padding(): マスク周辺クロップ                 │
│  ├─ Resize(518): BICUBIC補間でリサイズ                                  │
│  └─ rembg: 背景削除                                                     │
└────────────────────────────────┬────────────────────────────────────────┘
                                 │
                                 │ torch.Tensor (C, 518, 518) float32
                                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  Pointmap正規化 (sam3d_objects/data/dataset/tdfy/img_and_mask_transforms.py)
│  └─ SSIPointmapNormalizer:                                              │
│      ├─ scale = max(|p|) の中央値                                       │
│      ├─ shift = Pointmapの中央値                                        │
│      └─ normalized_p = (p - shift) / scale                              │
└────────────────────────────────┬────────────────────────────────────────┘
                                 │
                                 │ 正規化済みPointmap + scale/shift
                                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  条件埋め込み                                                            │
│  ├─ DINO v2: 画像 → (B, N_patches, 768) 特徴                           │
│  └─ PointPatchEmbed: Pointmap → (L, D) パッチ埋め込み                   │
└────────────────────────────────┬────────────────────────────────────────┘
                                 │
                                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  Stage 1: Sparse Structure生成                                          │
│  ├─ 入力: 条件埋め込み                                                   │
│  ├─ Flow Matching: 50ステップ (デフォルト)                               │
│  ├─ SS Decoder: 潜在 → バイナリ3Dグリッド (16³)                         │
│  └─ 出力: SparseTensor (N, 4) 座標                                      │
│                                                                         │
│  マルチビュー融合:                                                       │
│  └─ エントロピー重み付け (layer=9, alpha=30.0)                          │
└────────────────────────────────┬────────────────────────────────────────┘
                                 │
                                 │ SparseTensor coords (N, 4)
                                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  Stage 2: Structured Latent生成                                         │
│  ├─ 入力: Sparse座標 + 条件埋め込み                                      │
│  ├─ Flow Matching: 25ステップ (デフォルト)                               │
│  ├─ 正規化解除: slat * SLAT_STD + SLAT_MEAN                             │
│  └─ 出力: SparseTensor (N, 8) 特徴                                      │
│                                                                         │
│  マルチビュー融合:                                                       │
│  └─ エントロピー/可視性重み付け (layer=6, alpha=30.0)                   │
└────────────────────────────────┬────────────────────────────────────────┘
                                 │
                                 │ SparseTensor feats (N, 8)
                                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  デコード                                                                │
│  ├─ Gaussian Splatting: slat_decoder_gs → List[Gaussian]               │
│  ├─ Mesh (FlexiCubes): slat_decoder_mesh → MeshExtractResult           │
│  └─ Radiance Field: slat_decoder_rf → StrIVec                          │
└────────────────────────────────┬────────────────────────────────────────┘
                                 │
                                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  出力                                                                    │
│  ├─ result.glb: 3Dメッシュ                                              │
│  ├─ result.ply: 点群                                                    │
│  ├─ params.npz: ポーズ・スケール等                                      │
│  └─ weights/: 重み可視化 (オプション)                                   │
└─────────────────────────────────────────────────────────────────────────┘
```

### 5.2 データ型の遷移

| 段階 | データ型 | 値範囲 |
|------|----------|--------|
| 画像読み込み | `np.uint8` | 0-255 |
| PyTorch変換 | `torch.float32` | 0.0-1.0 |
| 前処理完了 | `torch.bfloat16` | 正規化済み |
| GPU処理 | `torch.bfloat16` | - |
| 最終出力 | `torch.float32` | - |

### 5.3 正規化統計

```python
# Stage 2 潜在空間の正規化パラメータ
SLAT_MEAN = [-2.169, -0.004, -0.134, -0.084, -0.527, 0.724, -1.141, 1.204]
SLAT_STD = [2.378, 2.386, 2.124, 2.175, 2.664, 2.371, 2.622, 2.685]
```

---

## 6. 入出力仕様

### 6.1 入力データ形式

**構造1**: `mask_prompt=None` の場合
```
input_path/
├── image1.png          # RGB/RGBA画像
├── image1_mask.png     # マスク（白=オブジェクト）
├── image2.png
├── image2_mask.png
└── ...
```

**構造2**: `mask_prompt=mask_folder_name` の場合
```
input_path/
├── images/
│   ├── 0.png
│   ├── 1.png
│   └── ...
└── mask_folder_name/
    ├── 0.png           # RGBA (アルファ=マスク)
    ├── 1.png
    └── ...
```

**マスク形式:**
- RGBA画像のアルファチャネル
- 255 = オブジェクト領域
- 0 = 背景領域

### 6.2 出力ファイル

| ファイル | 形式 | 内容 |
|----------|------|------|
| `result.glb` | GLB | 3Dメッシュ（テクスチャ付き） |
| `result.ply` | PLY | Gaussian Splatting点群 |
| `params.npz` | NPZ | ポーズ、スケール、回転等 |
| `inference.log` | LOG | 実行ログ・設定 |
| `result_overlay.glb` | GLB | View 0点群オーバーレイ（オプション） |
| `result_merged_scene.glb` | GLB | DA3シーンとのマージ（オプション） |
| `weights/` | DIR | 重み分布可視化（オプション） |

### 6.3 出力辞書構造

```python
output_dict = {
    # Stage 1出力
    "coords": torch.Tensor,           # (N, 4) Sparse座標
    "translation": np.ndarray,        # (3,) オブジェクト位置
    "scale": np.ndarray,              # (3,) スケール
    "rotation": np.ndarray,           # (4,) 四元数

    # Stage 2デコーディング出力
    "gaussian": List[Gaussian],       # Gaussian Splatting
    "mesh": MeshExtractResult,        # 三角形メッシュ
    "glb": trimesh.Trimesh,           # エクスポート可能GLB
    "gs": Gaussian,                   # 簡潔な参照

    # オプション
    "attention_maps": Dict,           # アテンション可視化用
}
```

---

## 7. 設定パラメータ

### 7.1 基本パラメータ

| パラメータ | 型 | デフォルト | 説明 |
|------------|-----|-----------|------|
| `--input_path` | str | **必須** | 入力ディレクトリパス |
| `--mask_prompt` | str | None | マスクフォルダ名 |
| `--image_names` | str | None | 使用画像名（カンマ区切り） |
| `--model_tag` | str | "hf" | モデルチェックポイントタグ |
| `--seed` | int | 42 | 乱数シード |

### 7.2 推論パラメータ

| パラメータ | 型 | デフォルト | 説明 |
|------------|-----|-----------|------|
| `--stage1_steps` | int | 50 | Stage 1反復回数 |
| `--stage2_steps` | int | 25 | Stage 2反復回数 |
| `--decode_formats` | str | "gaussian,mesh" | 出力形式 |

### 7.3 Stage 1 重み付けパラメータ

| パラメータ | 型 | デフォルト | 説明 |
|------------|-----|-----------|------|
| `--no_stage1_weighting` | flag | False | 重み付け無効化 |
| `--stage1_entropy_layer` | int | 9 | エントロピー計算層 |
| `--stage1_entropy_alpha` | float | 30.0 | Gibbs温度（高=選択的） |

### 7.4 Stage 2 重み付けパラメータ

| パラメータ | 型 | デフォルト | 説明 |
|------------|-----|-----------|------|
| `--no_stage2_weighting` | flag | False | 重み付け無効化 |
| `--stage2_weight_source` | str | "entropy" | 重みソース |
| `--stage2_entropy_alpha` | float | 30.0 | エントロピーGibbs温度 |
| `--stage2_visibility_alpha` | float | 30.0 | 可視性Gibbs温度 |
| `--stage2_attention_layer` | int | 6 | アテンション層 |
| `--stage2_attention_step` | int | 0 | diffusionステップ |
| `--stage2_min_weight` | float | 0.001 | 最小重み |
| `--self_occlusion_tolerance` | float | 4.0 | 自己オクルージョン許容度 |
| `--stage2_weight_combine_mode` | str | "average" | 混合モードの結合方法 |
| `--stage2_visibility_weight_ratio` | float | 0.5 | 可視性重み比率 |

### 7.5 可視化パラメータ

| パラメータ | 型 | デフォルト | 説明 |
|------------|-----|-----------|------|
| `--visualize_weights` | flag | False | 重み可視化保存 |
| `--compute_latent_visibility` | flag | False | 潜在可視性計算 |
| `--save_attention` | flag | False | アテンション保存 |
| `--save_stage2_init` | flag | False | Stage 2初期状態保存 |

### 7.6 DA3統合パラメータ

| パラメータ | 型 | デフォルト | 説明 |
|------------|-----|-----------|------|
| `--da3_output` | str | None | DA3出力npzパス |
| `--merge_da3_glb` | flag | False | DA3シーンとマージ |
| `--overlay_pointmap` | flag | False | 点群オーバーレイ |

### 7.7 パラメータチューニングガイド

**alpha値の調整:**
```
デフォルト (30.0): 保守的、推奨開始点
50.0-60.0:        積極的、シャープな重み分布
15.0-20.0:        より保守的、スムーズな重み
60.0+:            Winner-take-all（注意して使用）
```

**重みソースの選択:**
```
entropy (デフォルト): DA3なしで動作、一般的なケースに適合
visibility:          明確なオクルージョンがある場合、DA3必須
mixed:               両方を組み合わせ、DA3必須
```

---

## 8. 制限事項と依存関係

### 8.1 ハードウェア要件

| 項目 | 最小要件 | 推奨 |
|------|----------|------|
| GPU | CUDA対応GPU | NVIDIA RTX 3090+ |
| VRAM | 8GB | 24GB+ |
| RAM | 16GB | 32GB+ |
| CUDA | 12.1 | 12.1 |

### 8.2 ソフトウェア依存関係

**主要パッケージ:**
```
# 深層学習
torch==2.5.1+cu121
torchvision
torchaudio==2.5.1+cu121
xformers==0.0.28.post3
lightning==2.3.3

# 3D処理
pytorch3d
kaolin
open3d==0.18.0
trimesh
point-cloud-utils==0.29.5

# スパース演算
spconv-cu121==2.3.8

# 設定・ユーティリティ
hydra-core==1.3.2
loguru==0.7.2
einops
roma==1.5.1

# 深度推定
MoGe (git+https://github.com/microsoft/MoGe.git)
```

### 8.3 機能制限

| 制限項目 | 詳細 |
|----------|------|
| **ポーズ推定** | View 0からのみ取得（他ビューは形状のみ寄与） |
| **可視性重み付け** | DA3出力ファイルが必須 |
| **マルチビュー数** | 理論上無制限だが、VRAM制約あり |
| **入力解像度** | 518×518に正規化 |
| **出力解像度** | Sparse Structure: 16³グリッド |

### 8.4 依存関係の組み合わせ

```
必須の組み合わせ:
├─ --merge_da3_glb         → --da3_output 必須
├─ --stage2_weight_source visibility → --da3_output 必須
├─ --stage2_weight_source mixed      → --da3_output 必須
└─ --compute_latent_visibility       → --da3_output 必須
```

### 8.5 既知の問題点

1. **メモリ使用量**: マルチビュー数が増えるとVRAM消費が線形増加
2. **処理時間**: 重み付け有効時は2パス必要で処理時間増加
3. **DA3依存**: 可視性ベース重み付けは外部ツールに依存

---

## 9. 主要クラス・関数リファレンス

### 9.1 推論パイプライン

| クラス/関数 | ファイル | 役割 |
|-------------|----------|------|
| `InferencePipeline` | `pipeline/inference_pipeline.py` | メイン推論エンジン |
| `Inference` | `notebook/inference.py` | 高レベル推論クラス |
| `sample_sparse_structure()` | `inference_pipeline.py:759` | Stage 1生成 |
| `sample_slat()` | `inference_pipeline.py:838` | Stage 2生成 |
| `decode_slat()` | `inference_pipeline.py:706` | 3Dデコード |

### 9.2 モデルコンポーネント

| クラス/関数 | ファイル | 役割 |
|-------------|----------|------|
| `FlowMatching` | `generator/flow_matching/model.py` | 確率的生成 |
| `SparseStructureVAE` | `models/sparse_structure_vae.py` | 3D構造圧縮 |
| `Dino` | `dit/embedder/dino.py` | DINO v2特徴抽出 |
| `SLatGaussianDecoder` | `decoder_gs.py` | Gaussian出力 |
| `SLatMeshDecoder` | `decoder_mesh.py` | メッシュ出力 |

### 9.3 マルチビュー処理

| クラス/関数 | ファイル | 役割 |
|-------------|----------|------|
| `AttentionCollector` | `multi_view_weighted.py` | アテンション収集 |
| `compute_entropy_weights()` | `multi_view_weighted.py` | エントロピー重み計算 |
| `LatentWeightManager` | `utils/latent_weighting.py` | 重み管理 |
| `CrossAttentionLogger` | `utils/cross_attention_logger.py` | アテンションログ |

### 9.4 データ処理

| クラス/関数 | ファイル | 役割 |
|-------------|----------|------|
| `load_images_and_masks()` | `notebook/load_images_and_masks.py` | データ読み込み |
| `PreProcessor` | `data/dataset/tdfy/preprocessor.py` | 前処理パイプライン |
| `SSIPointmapNormalizer` | `img_and_mask_transforms.py` | Pointmap正規化 |

---

## 付録A: 実行例

### A.1 基本的なマルチビュー推論

```bash
python run_inference_weighted.py \
    --input_path ./data/example \
    --mask_prompt stuffed_toy \
    --image_names 0,1,2,3,4,5,6,7
```

### A.2 重み付け無効（シンプル平均）

```bash
python run_inference_weighted.py \
    --input_path ./data/example \
    --mask_prompt stuffed_toy \
    --image_names 0,1,2,3,4,5,6,7 \
    --no_stage1_weighting \
    --no_stage2_weighting
```

### A.3 可視性ベース重み付け

```bash
python run_inference_weighted.py \
    --input_path ./data/example \
    --mask_prompt stuffed_toy \
    --image_names 0,1,2,3,4,5,6,7 \
    --da3_output ./da3_outputs/example/da3_output.npz \
    --stage2_weight_source visibility
```

### A.4 カスタム重み付けパラメータ

```bash
python run_inference_weighted.py \
    --input_path ./data/example \
    --mask_prompt stuffed_toy \
    --image_names 0,1,2,3,4,5,6,7 \
    --stage1_entropy_alpha 60.0 \
    --stage2_entropy_alpha 60.0 \
    --visualize_weights
```

---

## 付録B: トラブルシューティング

| 問題 | 原因 | 解決策 |
|------|------|--------|
| CUDA out of memory | VRAMが不足 | ビュー数を減らす、バッチサイズを小さく |
| 可視性重み付けエラー | DA3出力がない | `--da3_output`を指定 |
| 結果が均一/ぼやけ | alpha値が低すぎる | `--stage1_entropy_alpha`を50-60に増加 |
| アーティファクト | alpha値が高すぎる | alpha値を15-20に減少 |
| ポーズがずれる | View 0の品質が低い | 最良の画像をView 0に配置 |

---

*本ドキュメントはMV-SAM3Dプロジェクトの構造と動作を包括的に記述したものです。*
