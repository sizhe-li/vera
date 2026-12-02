# configurations

We use [Hydra](https://hydra.cc/docs/intro/) to manage configurations. Change/Add the yaml files in this folder
to change the default configurations. You can also override the default configurations by 
passing command line arguments.

All configurations are automatically saved in wandb run.

## Recipes

`config.yaml` is the base configuration of `python -m vera.main`. Each top-level `config_*.yaml` is a
recipe that selects an `experiment`, a `dataset` and an `algorithm` from the folders here, for example

```bash
python -m vera.main --config-name=config_pusht_dpt_jacobian
```

[TRAINING.md](../../TRAINING.md) describes the main recipes and the data each one reads.
