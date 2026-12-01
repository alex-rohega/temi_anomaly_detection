pip install -r requirements.txt

# 1. Fase 0 (verificación en MVTec AD: Tile o Carpet)
python train_and_eval.py \
  --dataset_type mvtec \
  --data_root ./mvtec_ad \
  --mvtec_category tile \
  --output_dir ./outputs_mvtec_tile

# 2. Entrenamiento y comparación completa en tu dataset de Temi (3 semillas)
python3 train_and_eval.py \
  --dataset_type temi \
  --data_root /home/cdia-1/Documentos/temi_anomaly_detection/dataset_temi \
  --output_dir ./outputs_temi \
  --deduplicate_bursts \
  --only_stabilized