"""Evaluate a trained ambulance Method A checkpoint and append a text log."""

import argparse
import random
from pathlib import Path

from run_method_a import add_dispatch_args, log_result, run_episode, validate_dispatch_args


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_dispatch_args(parser, evaluating=True)
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--model_path", type=Path)
    weights.add_argument("--pretrain_model_path", type=Path)
    parser.add_argument("--output_path", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--stochastic", action="store_true", help="Evaluate with Gaussian noise")
    args = parser.parse_args()
    if args.model_path is None and args.pretrain_model_path is None:
        args.model_path = Path("runs/method_a_no_null_entropy/latest.pth")
        if not args.model_path.is_file():
            args.model_path = Path("latest.pth")
    validate_dispatch_args(args)

    import numpy as np
    import torch

    from ma2sa_method_a.Order_Env import Demand
    from ma2sa_method_a.Platform import Platform, reward_func_generator
    from ma2sa_method_a.Worker import Buffer, Worker

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(f"cuda:{args.cuda}" if torch.cuda.is_available() and not args.cpu else "cpu")
    platform = Platform(discount_factor=args.gamma, njobs=args.njobs)
    demand = Demand(demand_path=args.demand_path)
    worker = Worker(
        Buffer(capacity=1, episode_capacity=1), gamma=args.gamma, max_step=args.max_step,
        num=args.worker_num, device=device, zone_table_path=args.zone_table_path,
        hospital_table_path=args.hospital_path, EMS_table=args.ems_path,
        model_path=args.model_path, pretrain_model_path=args.pretrain_model_path,
        njobs=args.njobs, bi_direction=args.bi_direction, dropout=args.dropout,
        compression=args.compression, sigma=args.sigma, train_v=False,
    )
    reward_func = reward_func_generator(args.reward_parameter, args.order_threshold)
    checkpoint_path = args.model_path or args.pretrain_model_path
    output_path = args.output_path or checkpoint_path.with_name("eval_result.txt")
    if output_path.resolve() == checkpoint_path.resolve():
        parser.error("--output_path must differ from the checkpoint path")
    for hour in args.hour:
        result = run_episode(
            worker, platform, demand, args, reward_func, 0,
            hour=hour, training=False, stochastic=args.stochastic,
        )
        log_result(
            output_path,
            "Order {orders} | Reward: {reward}, Delivery Time: {delivery} , "
            "Pickup Time: {pickup}".format(**result),
        )
    print(f"Saved evaluation results to {output_path}")


if __name__ == "__main__":
    main()
