# Ride-sharing

The original MA2SA pretraining implementation is in `pretrain/`. The latest
centralized Method A fine-tuning implementation is in `finetune/`. Download
the NYC TLC trip records from the [NYC TLC Trip Record Data page](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page)
and generate `data/Manhattan_dic.pkl` with `data/Manhattan_dic.py`.

```bash
cd finetune
python run_method_a.py
```

The default inputs are `pretrain.pth`, `ViT_pretrain.pth`, and the files under
`../data/`, matching the earlier project layout. Evaluation loads a complete
Method A checkpoint with `python evaluate_method_a.py --model_path runs/method_a_no_null_entropy/best.pth`.
The default `--entropy_rate` is `0.05`, and `V(s)` is disabled unless
`--train_v` is supplied. The pretraining command remains `python train.py` in
`pretrain/`.
