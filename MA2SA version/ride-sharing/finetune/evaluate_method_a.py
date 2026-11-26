"""Evaluate a saved Version-A Ride checkpoint without updating parameters.

The new Worker.observe method already performs the masked maximum-cardinality
matching. It returns ``(assignment, order_state)`` rather than a Q matrix, so
the legacy ``assign(q_value)`` call must not be used here.
"""

from __future__ import annotations

import argparse
import pickle
import random
from pathlib import Path

import numpy as np
import torch
import tqdm


def get_args():
    parser = argparse.ArgumentParser(
        description="Evaluate a saved Version-A Ride checkpoint."
    )
    parser.add_argument("--day", type=int, default=17)
    parser.add_argument("--hour", type=int, nargs="+", default=[14, 17, 20, 21, 22])
    parser.add_argument("--max_step", type=int, default=30)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--worker_num", type=int, default=1000)
    parser.add_argument("--demand_sample_rate", type=float, default=0.99)
    parser.add_argument("--order_max_wait_time", type=float, default=5.0)
    parser.add_argument("--order_threshold", type=float, default=40.0)
    parser.add_argument(
        "--reward_parameter",
        type=float,
        nargs="+",
        default=[3.0, 1.0, 3.0, 1.0, 3.0, 5.0],
    )
    parser.add_argument("--compression", action="store_true", default=False)
    parser.add_argument("--njobs", type=int, default=12)

    # Version A normally evaluates a complete fine-tuned state_dict through
    # model_path.  pretrain_model_path is retained for a pretraining-only
    # comparison when its sibling ViT_<checkpoint-name> also exists.
    parser.add_argument("--model_path", type=Path, default=None)
    parser.add_argument("--pretrain_model_path", type=Path, default=None)
    parser.add_argument("--zone_dic_path", type=Path, default=Path("../data/Manhattan_dic.pkl"))
    parser.add_argument(
        "--demand_path",
        type=Path,
        default=Path("../data/yellow_tripdata_2024-07.parquet"),
    )
    parser.add_argument("--sigma", type=float, default=0.05)
    parser.add_argument("--cpu", action="store_true", default=False)
    parser.add_argument("--cuda", type=str, default="0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Use the fixed Gaussian perturbation during evaluation.",
    )
    parser.add_argument(
        "--output_path",
        type=Path,
        default=None,
        help="Optional text-log path. By default it is saved beside the checkpoint.",
    )
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def mean_or_nan(values):
    return float(np.mean(values)) if values else float("nan")


def evaluate_hour(worker, platform, demand, args, reward_func, hour):
    worker.reset(train=False)
    platform.reset(discount_factor=args.gamma)
    demand.reset(
        day=args.day,
        hour=hour,
        p_sample=args.demand_sample_rate,
        wait_time=args.order_max_wait_time,
        compression=args.compression,
        max_step=args.max_step,
    )

    order_amount = len(demand.filtered_demand)
    steps = range(args.max_step)
    if not args.quiet:
        steps = tqdm.tqdm(steps, desc=f"day={args.day}, hour={hour}")

    for step in steps:
        # New Worker.observe returns the decoded assignment directly.
        assignment, order_state = worker.observe(
            demand.current_demand, step, stochastic=args.stochastic
        )
        feedback = platform.feedback(
            worker.observe_space,
            worker.current_orders,
            worker.current_order_num,
            assignment,
            order_state,
            args.order_threshold,
            reward_func,
            step,
        )
        (
            feedback_table,
            new_route_table,
            new_route_time_table,
            new_remaining_time_table,
            new_total_travel_time_table,
            new_detour_table,
            assignment,
            reward,
        ) = feedback
        worker.update(
            feedback_table,
            new_route_table,
            new_route_time_table,
            new_remaining_time_table,
            new_total_travel_time_table,
            new_detour_table,
            reward,
            assignment,
            order_state,
            step == args.max_step - 1,
            0,
        )
        demand.pickup([order for order in assignment if order is not None])
        demand.update()

    served = int(platform.Pickup_Num)
    return {
        "day": args.day,
        "hour": hour,
        "orders_in_window": int(order_amount),
        "served_orders": served,
        "served_rate": float(served / order_amount) if order_amount else 0.0,
        "reward": float(platform.Total_Reward),
        "delivery_time": mean_or_nan(worker.Pass_Travel_Time),
        "detour_time": mean_or_nan(worker.Detour_Time),
        "pickup_time": float(platform.Pickup_Time / served) if served else float("nan"),
        "confirmation_time": (
            float(platform.Confirmation_Time / served) if served else float("nan")
        ),
        "lost_orders": int(demand.num_lost_demand),
        "orders_left_after_window": int(len(demand.current_demand)),
        "stochastic_policy": bool(args.stochastic),
    }


def main():
    args = get_args()
    if args.model_path is None and args.pretrain_model_path is None:
        args.model_path = Path("./best.pth")
    if args.model_path is not None and args.pretrain_model_path is not None:
        raise SystemExit("Pass either --model_path or --pretrain_model_path, not both")
    if args.model_path is not None and not args.model_path.exists() and args.pretrain_model_path is None:
        raise SystemExit(
            f"Version-A checkpoint not found: {args.model_path}. "
            "Pass --model_path to latest.pth or best.pth, or provide "
            "--pretrain_model_path for a pretraining-only checkpoint."
        )
    if args.pretrain_model_path is not None and not args.pretrain_model_path.exists():
        raise SystemExit(f"Pretraining checkpoint not found: {args.pretrain_model_path}")
    if not args.zone_dic_path.exists():
        raise SystemExit(f"Zone dictionary not found: {args.zone_dic_path}")
    if not args.demand_path.exists():
        raise SystemExit(f"Demand file not found: {args.demand_path}")
    if args.max_step < 1 or args.worker_num < 1:
        raise SystemExit("--max_step and --worker_num must be positive")
    if not 0 < args.demand_sample_rate <= 1:
        raise SystemExit("--demand_sample_rate must be in (0, 1]")
    if not np.isfinite(args.sigma) or args.sigma < 0:
        raise SystemExit("--sigma must be finite and non-negative")
    if args.compression:
        args.max_step //= 2

    set_seed(args.seed)
    device = torch.device(
        f"cuda:{args.cuda}" if torch.cuda.is_available() and not args.cpu else "cpu"
    )

    # Delayed imports keep --help usable without the project dependencies.
    from ma2sa_method_a.Order_Env import Demand
    from ma2sa_method_a.Platform import Platform, reward_func_generator
    from ma2sa_method_a.Worker import Buffer, Worker

    with args.zone_dic_path.open("rb") as stream:
        zone_table = pickle.load(stream)["zone_num"]
    platform = Platform(discount_factor=args.gamma, njobs=args.njobs)
    demand = Demand(demand_path=str(args.demand_path), zone_table=zone_table)
    worker = Worker(
        Buffer(capacity=1, episode_capacity=1),
        gamma=args.gamma,
        max_step=args.max_step,
        num=args.worker_num,
        device=device,
        zone_table_path=str(args.zone_dic_path),
        model_path=str(args.model_path) if args.model_path is not None else None,
        njobs=args.njobs,
        compression=args.compression,
        pretrain_model_path=(
            str(args.pretrain_model_path)
            if args.pretrain_model_path is not None
            else None
        ),
        sigma=args.sigma,
        train_v=False,
    )
    reward_func = reward_func_generator(args.reward_parameter, args.order_threshold)
    results = [evaluate_hour(worker, platform, demand, args, reward_func, hour) for hour in args.hour]
    checkpoint_path = (
        args.model_path if args.model_path is not None else args.pretrain_model_path
    )
    output_path = args.output_path or checkpoint_path.parent / "eval_result.txt"
    for result in results:
        log = (
            f"Order {result['orders_in_window']} | Reward: {result['reward']}, "
            f"Served Rate: {result['served_rate']} , "
            f"Delivery Time: {result['delivery_time']} , "
            f"Detour Time: {result['detour_time']} , "
            f"Pickup Time: {result['pickup_time']} , "
            f"Confirmation Time: {result['confirmation_time']}"
        )
        print(log)
        with output_path.open("a", encoding="utf-8") as stream:
            stream.write(log + "\n")
    print(f"Saved evaluation results to {output_path}")


if __name__ == "__main__":
    main()
