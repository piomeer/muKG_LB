# µKG GPU 並列負例サンプリング 動作デモ（提出用パッケージ）

> **位置づけに関する明記**
> - 本作品は **研究用プログラム（修士研究：知識グラフ補完学習の高速化）** であり、**ゲーム作品ではありません**。ゲームエンジンも使用していません。
> - GPU 並列化は **自作 CUDA カーネル（`.cu`）ではなく、PyTorch 標準テンソル演算**（`torch.randint` / `torch.searchsorted` / `torch.where` / `torch.argsort` 等）を用いて実装しています。
> - 外部データセットのダウンロードや論文未完成章のコードには依存せず、内蔵の合成知識グラフ（300 エンティティ・12 関係）を用いて単体で動作確認できます。

---

## 1. 動作環境と最短実行手順

### 必須環境
- **OS**: Windows 10/11、Linux、macOS（WSL2 含む）
- **Python**: 3.10 以上
- **ライブラリ**: `torch >= 2.0.0`、`numpy >= 1.24.0`（`requirements_demo.txt` に記載）
  - **GPU なし PC でも動作します**（CPU 自動フォールバック）。
  - **CUDA 対応 GPU がある環境では自動で GPU を使用します**（`--device cpu` / `--device cuda` で明示指定も可能）。

### 依存パッケージの導入例（未導入の場合）
GPU なしの一般的な PC では、軽量な CPU 版 PyTorch を推奨します。

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install numpy
```

### 実行方法（1 コマンド / ダブルクリック）
- **Windows（ダブルクリックまたはコマンドプロンプト）**:
  - `run_demo.bat` をダブルクリック、または `run_demo.bat` を実行
- **コマンドライン（Windows / Linux / macOS / WSL 共通）**:
  ```bash
  python demo.py
  ```
  - Linux / macOS / WSL 用ラッパー: `bash run_demo.sh`
  - 短時間スモーク確認（10 エポック）: `python demo.py --quick`
  - 同梱単体テストも同時に実行: `python demo.py --run-tests`
  - 直接 `unittest` を実行: `python -m unittest discover -s tests -p "test_mechanism_sampling.py" -v`

---

## 2. PyInstaller 単一 `.exe` を同梱しない理由

本パッケージでは、応募要項の「実行ファイル」として **単一 `.exe`（PyInstaller）ではなく起動スクリプト（`run_demo.bat` / `run_demo.sh`）＋ `demo.py`** を採用しています。理由は以下の技術的検証に基づくものです。

1. **ランタイム容量の肥大化**: PyTorch を同梱した PyInstaller `--onefile` 実行ファイルは CPU 版でも約 150〜250 MB 以上（CUDA 版では 1 GB 超）となり、採用窓口での提出・展開に不向きです。
2. **起動時展開の遅延と誤検知リスク**: `--onefile` 形式は毎回一時フォルダへの展開時間が生じ、また未署名バイナリは Windows Defender / 企業セキュリティ環境で誤検知・ブロックされやすくなります。
3. **GPU 自動利用の柔軟性維持**: CPU 版で固定ビルドすると、評価環境の GPU（CUDA）を自動活用できなくなります。スクリプト方式であれば同一コードのまま CPU / GPU 双方で実行できます。

---

## 3. デモの実行内容と確認できる出力

`demo.py` は 1 回の実行で以下の 3 段階を自動実行し、標準出力および `demo_output/demo_summary.json` に結果を出力します。

1. **Stage 1: サンプリング不変条件・正当性検証（`A`, `M00`, `M10`, `M11`）**
   - 既知訓練トリプルとの衝突件数が `0` であること、元正例自身のリークが `0` であること、方向ルール（`M00` が 50/50 混合、`M10`/`M11` が正例ごとに 100% 単方向）、`M11` の行内完全重複排除（`32/32` 固有）を検証します。
2. **Stage 2: 負例サンプリング速度マイクロベンチマーク（`batch=256, K=64`）**
   - 上流 `µKG` 方式 `A (CPUSampler)` と提案実装 `M10` / `M11 (PolicySampler)` のバッチあたり中央値レイテンシ（ms）と倍率を比較します。
3. **Stage 3: 最小 TransE 学習・Filtered 評価（`A` 対 `M10`）**
   - 同一初期重み・同一バッチ順から `TransE (dim=64)` を学習し、学習前（Epoch 0）と最終 Epoch の損失低下および Filtered MRR / Hits@1 / Hits@10 の改善、ステップ内訳時間（サンプリング・転送・順伝播・逆伝播・更新）を比較します。

### 実測環境・所要時間・代表出力（解凍先ディレクトリでの実測値）

以下は `MAHE_spike_chunsoft_demo.zip` を別ディレクトリに解凍した状態で実測した結果です（Python 3.13.9 / PyTorch 2.11.0+cu130）。

- **CPU モード（`python demo.py --device cpu`）**: 所要時間 **約 4.77 秒**
  - Stage 1: `A` / `M00` / `M10` / `M11` すべて `PASS`（`collisions=0`, `pos_leak=0`, `M11` 行内一意 `32-32/32`）
  - Stage 2（`batch=256, K=64` 中央値）: `A` `10.499 ms` → `M10 (CPU)` `1.301 ms`（`8.07x`）
  - Stage 3（30 epoch）: 未学習 `MRR=0.0153 / H@10=0.0208` → `A` `1.93 s, MRR=0.1167, H@10=0.3583`、`M10 (CPU)` `0.81 s, MRR=0.1070, H@10=0.3375`
- **GPU モード（`python demo.py --device cuda`, RTX 4060 Laptop GPU）**: 所要時間 **約 4.74 秒**
  - Stage 2（`batch=256, K=64` 中央値）: `A` `10.615 ms` → `M10 (CUDA)` `1.398 ms`（`7.59x`）
  - Stage 3（30 epoch）: 未学習 `MRR=0.0153 / H@10=0.0208` → `A` `1.67 s, MRR=0.1153, H@10=0.3458`、`M10 (CUDA)` `0.87 s, MRR=0.1031, H@10=0.3125`
- **単体テスト（`python -m unittest discover -s tests -p "test_mechanism_sampling.py" -v`）**: 7 件すべて `OK`（`0.274s`）

---

## 4. 制約事項・誠実な開示

- 本デモは一般 PC で数秒〜数十秒以内に完結させるため、**内蔵の合成小規模知識グラフ**（300 エンティティ・12 関係・訓練 1,200 件・検証 120 件）を使用しています。修士論文の本番実験（FB15k-237・14,541 エンティティ・272,115 訓練トリプル・RTX 3070）の規模とは異なります。
- **CPU モード実行時**は Python ループ版（`A`）に対するベクトル化テンソル演算（`M10`/`M11`）の挙動と速度差を示しますが、論文で報告している GPU 学習全体 8.44 倍高速化の確認には CUDA 環境が必要です。
- 関連ファイルの一覧および本人担当箇所の詳細は [作品説明_担当箇所リスト.md](作品説明_担当箇所リスト.md) と `MANIFEST.json` をご参照ください。
