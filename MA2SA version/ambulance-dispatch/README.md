# Ambulance dispatch

The original MA2SA pretraining implementation is in `pretrain/`. The latest
centralized Method A fine-tuning implementation is in `finetune/`. The data
preparation scripts in `data/` use the public New York EMS incident records,
hospital directory, regional EMS locations, and ZIP-code coordinates. Their
source links and expected filenames are described in the scripts and in the
original task documentation.

```bash
cd finetune
python run_method_a.py
```

The defaults read `pretrain.pth`, `ViT_pretrain.pth`, and the four files under
`../data/`, matching the earlier layout. Evaluation loads a complete Method A
checkpoint with `python evaluate_method_a.py --model_path runs/method_a_no_null_entropy/best.pth`.
The default `--entropy_rate` is `0.05`, and `V(s)` is disabled unless
`--train_v` is supplied. The pretraining command remains `python train.py` in
`pretrain/`.
