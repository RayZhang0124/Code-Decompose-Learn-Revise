@echo off
setlocal

set "PY=D:\anaconda\anaconda\envs\tsforecast\python.exe"
set "ROOT=D:\TsLib\Time-Series-Library-main"

pushd "%ROOT%"
set "PYTHONPATH=%CD%"

REM ===================== OURS: full model (SL + BRDL + PIR) =====================
%PY% %ROOT%\scripts\train_ours.py --npz_root dataset/data_sample_npz/AEMO_NSW --dataset_name AEMO_NSW --model_name ours_L192H96_BRDL1_SL1_PIR1 --sl 1 --dl 1 --brdl 1 --epochs 20
%PY% %ROOT%\scripts\test_ours.py  --npz_root dataset/data_sample_npz/AEMO_NSW --dataset_name AEMO_NSW --model_name ours_L192H96_BRDL1_SL1_PIR1 --backbone_ckpt runs/AEMO_NSW/ours_L192H96_BRDL1_SL1_PIR1/backbone.pth --pir 1 --k 8 --gamma 1.0 --tau 4.0 --alpha_mode linear --batch_size 32 --bank_batch_size 256 --device cuda
%PY% %ROOT%\scripts\test_lasso.py --npz_root dataset/data_sample_npz/AEMO_NSW --dataset_name AEMO_NSW --model_name Lasso_L192H96_a1e-3 --alpha 1e-3 --do_val --inverse 1

REM ===================== ABLATION: without SL =====================
%PY% %ROOT%\scripts\train_ours.py --npz_root dataset/data_sample_npz/AEMO_NSW --dataset_name AEMO_NSW --model_name ours_L192H96_BRDL1_SL0_PIR1 --sl 0 --dl 1 --brdl 1 --epochs 20
%PY% %ROOT%\scripts\test_ours.py  --npz_root dataset/data_sample_npz/AEMO_NSW --dataset_name AEMO_NSW --model_name ours_L192H96_BRDL1_SL0_PIR1 --backbone_ckpt runs/AEMO_NSW/ours_L192H96_BRDL1_SL0_PIR1/backbone.pth --pir 1 --k 8 --gamma 1.0 --tau 4.0 --alpha_mode linear --batch_size 32 --bank_batch_size 256 --device cuda

REM ===================== ABLATION: without BRDL =====================
%PY% %ROOT%\scripts\train_ours.py --npz_root dataset/data_sample_npz/AEMO_NSW --dataset_name AEMO_NSW --model_name ours_L192H96_BRDL0_SL1_PIR1 --sl 1 --dl 0 --brdl 0 --epochs 20
%PY% %ROOT%\scripts\test_ours.py  --npz_root dataset/data_sample_npz/AEMO_NSW --dataset_name AEMO_NSW --model_name ours_L192H96_BRDL0_SL1_PIR1 --backbone_ckpt runs/AEMO_NSW/ours_L192H96_BRDL0_SL1_PIR1/backbone.pth --pir 1 --k 8 --gamma 1.0 --tau 4.0 --alpha_mode linear --batch_size 32 --bank_batch_size 256 --device cuda

REM ===================== ABLATION: without PIR =====================
%PY% %ROOT%\scripts\train_ours.py --npz_root dataset/data_sample_npz/AEMO_NSW --dataset_name AEMO_NSW --model_name ours_L192H96_BRDL1_SL1_PIR0 --sl 1 --dl 1 --brdl 1 --epochs 20
%PY% %ROOT%\scripts\test_ours.py  --npz_root dataset/data_sample_npz/AEMO_NSW --dataset_name AEMO_NSW --model_name ours_L192H96_BRDL1_SL1_PIR0 --backbone_ckpt runs/AEMO_NSW/ours_L192H96_BRDL1_SL1_PIR0/backbone.pth --pir 0 --k 8 --gamma 1.0 --tau 4.0 --alpha_mode linear --batch_size 32 --bank_batch_size 256 --device cuda

REM ===================== BASELINES =====================
%PY% %ROOT%\run.py --task_name long_term_forecast --is_training 1 --root_path ./dataset/curated_csv/ --data_path AEMO_NSW.csv --data custom --model_id DLinear_sl192_pl96 --model DLinear --features S --target OT --freq h --seq_len 192 --label_len 96 --pred_len 96 --enc_in 1 --dec_in 1 --c_out 1 --train_epochs 3 --batch_size 32 --learning_rate 0.0001 --patience 3 --itr 1 --num_workers 2 --gpu 0
%PY% %ROOT%\run.py --task_name long_term_forecast --is_training 1 --root_path ./dataset/curated_csv/ --data_path AEMO_NSW.csv --data custom --model_id PatchTST_sl192_pl96 --model PatchTST --features S --target OT --freq h --seq_len 192 --label_len 96 --pred_len 96 --enc_in 1 --dec_in 1 --c_out 1 --train_epochs 3 --batch_size 32 --learning_rate 0.0001 --patience 3 --itr 1 --num_workers 2 --gpu 0
%PY% %ROOT%\run.py --task_name long_term_forecast --is_training 1 --root_path ./dataset/curated_csv/ --data_path AEMO_NSW.csv --data custom --model_id AutoformerT_sl192_pl96 --model Autoformer --features S --target OT --freq h --seq_len 192 --label_len 96 --pred_len 96 --enc_in 1 --dec_in 1 --c_out 1 --train_epochs 3 --batch_size 32 --learning_rate 0.0001 --patience 3 --itr 1 --num_workers 2 --gpu 0
%PY% %ROOT%\run.py --task_name long_term_forecast --is_training 1 --root_path ./dataset/curated_csv/ --data_path AEMO_NSW.csv --data custom --model_id iTransformer_sl192_pl96 --model iTransformer --features S --target OT --freq h --seq_len 192 --label_len 96 --pred_len 96 --enc_in 1 --dec_in 1 --c_out 1 --train_epochs 3 --batch_size 32 --learning_rate 0.0001 --patience 3 --itr 1 --num_workers 2 --gpu 0

REM ===================== CONVERT + EVAL =====================
%PY% %ROOT%\scripts\convert_baseline_to_runs.py --raw_results %ROOT%\results --baseline_runs %ROOT%\baseline_runs\AEMO_NSW --output_runs %ROOT%\runs\AEMO_NSW
%PY% %ROOT%\scripts\eval_runs_dataset.py --runs_dir runs/AEMO_NSW

echo DONE
REM pause
exit /b 0