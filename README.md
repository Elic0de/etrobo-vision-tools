# YOLOデータセット生成手順（CVAT手アノテーション方針）

## 目的
`raspi/runs` に保存された走行ログ（`camera.mp4`）から、CVATで手アノテーションするための画像を作り、YOLO学習に使います。

## 前提
- `raspi/config/mission.yaml` の `recording.enabled: true`
- 走行後に `raspi/runs/<run_id>/camera.mp4` が存在すること
- Python依存をセットアップ済み（`make init-python`）

## 1. 走行ログを作成
```bash
make raspi
```

生成確認:
```bash
find raspi/runs -maxdepth 2 -name camera.mp4 -ls
```

## 2. CVAT用画像を抽出
```bash
make cvat-frames
```

内部で実行されるコマンド:
```bash
raspi/venv/bin/python3 tools/vision/export_cvat_frames.py \
  --runs-dir raspi/runs \
  --out-dir datasets/cvat/images \
  --stride 3
```

生成物:
- `datasets/cvat/images/<run_id>/*.jpg`

## 3. CVATで手アノテーション
1. CVATで新規タスク作成
2. `datasets/cvat/images` 配下の画像をアップロード
3. ラベル（例: `bottle`, `marker`, `line`, `color`）を作成
4. Bounding Box でアノテーション
5. `YOLO 1.1` 形式でエクスポート

## 4. エクスポート結果を配置
CVATから出力したYOLOデータセットを以下に配置します（構成例）。
- `datasets/raspi_yolo/images/train`
- `datasets/raspi_yolo/images/val`
- `datasets/raspi_yolo/images/test`
- `datasets/raspi_yolo/labels/train`
- `datasets/raspi_yolo/labels/val`
- `datasets/raspi_yolo/labels/test`
- `datasets/raspi_yolo/data.yaml`

## 5. 学習（Ultralytics例）
```bash
python3 -m venv yolo-venv
source yolo-venv/bin/activate
pip install ultralytics

yolo detect train \
  model=yolo11n.pt \
  data=datasets/raspi_yolo/data.yaml \
  imgsz=640 \
  epochs=80 \
  batch=16
```

## 6. モデル適用
学習後の `best.pt` を配置し、`raspi/config/mission.yaml` を更新します。

例:
```yaml
detection:
  backend: yolo # or hybrid
  yolo_model_path: /path/to/best.pt
```

## 補足
- 参考として、`make yolo-dataset`（`detections.csv` 由来の擬似ラベル生成）も残しています。
- 精度優先の場合は本ドキュメントのCVAT手アノテーション方針を推奨します。
- `camera.mp4` がない run は自動スキップされます。
# 注記（2026-05-09）

YOLO/QR などの Vision 実験ツールは `etrobo-vision-tools` へ分離予定です。  
このドキュメントの手順は移行前提の参考情報として扱ってください。
