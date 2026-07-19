# TronCamp 模型提交

以下命令用于提交 `platform_swing_fix_from_40500/model_43000.pt` 训练结果。为避免将队伍令牌提交到 Git，先把令牌保存到当前终端的环境变量中：

```bash
export TRON_TOKEN='<你的队伍令牌>'
```

## 构建并提交

```bash
python solution_dir/build_policy.py \
  --actor logs/rsl_rl/sfyg_tron_2a_tron_camp/2026-07-19_16-25-23_platform_swing_fix_from_40500/exported/policy.pt \
  --encoder logs/rsl_rl/sfyg_tron_2a_tron_camp/2026-07-19_16-25-23_platform_swing_fix_from_40500/exported/encoder.pt \
  --output solution_dir/policy.pt && \
python submit.py \
  --token="$TRON_TOKEN" \
  --competition tron \
  --robot sfyg_tron2a \
  --ckpt-file solution_dir/policy.pt \
  --code-dir solution_dir
```

`--ckpt-file` 会单独上传权重，因此打包 `--code-dir` 时显示“已排除 `policy.pt`”是正常行为，并不代表权重没有上传。

## 查看提交状态

```bash
python submit.py \
  --token="$TRON_TOKEN" \
  --status
```

每次打开新的终端或 tmux 会话后，如果没有配置永久环境变量，需要重新执行 `export TRON_TOKEN=...`。
