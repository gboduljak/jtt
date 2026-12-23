import argparse
import hashlib
import os

import torch.distributed as dist
import wandb


def is_main_process():
    return dist.get_rank() == 0


def namespace_to_dict(namespace):
    return {
        k: namespace_to_dict(v) if isinstance(v, argparse.Namespace) else v
        for k, v in vars(namespace).items()
    }


def generate_run_id(exp_name):
    # https://stackoverflow.com/questions/16008670/how-to-hash-a-string-into-8-digits
    return str(int(hashlib.sha256(exp_name.encode('utf-8')).hexdigest(), 16) % 10 ** 8)


def initialize(args, exp_name, project_name):
    config_dict = namespace_to_dict(args)
    id_suffix = os.environ.get("JTT_WANDB_ID_SUFFIX", "")
    wandb.login()
    wandb.init(
        project=project_name,
        name=exp_name,
        config=config_dict,
        id=generate_run_id(exp_name + id_suffix),
        resume="allow",
    )


def log(stats, step=None):
    if is_main_process():
        wandb.log({k: v for k, v in stats.items()}, step=step)
