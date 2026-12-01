"""Fine-tune MA2SA for ambulance dispatch."""

import argparse
import math
from pathlib import Path


def add_dispatch_args(parser, *, evaluating=False):
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--max_step", type=int, default=60)
    parser.add_argument("--worker_num", type=int, default=400)
    parser.add_argument("--demand_sample_rate", type=float, default=0.95)
    parser.add_argument("--order_max_wait_time", type=float, default=60.0)
    parser.add_argument("--order_threshold", type=float, default=40.0)
    parser.add_argument("--reward_parameter", type=float, nargs=3, default=[10.0, 1.0, 1.0])
    parser.add_argument("--day", type=int, default=1)
    if evaluating:
        parser.add_argument("--hour", type=int, nargs="+", default=[7, 8, 16, 19, 21])
    else:
        parser.add_argument("--hour", type=int, default=11)
    parser.add_argument("--compression", action="store_true")
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--bi_direction", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--cuda", default="0")
    parser.add_argument("--njobs", type=int, default=12)
    parser.add_argument("--zone_table_path", type=Path, default=Path("../data/NY_dic.pkl"))
    parser.add_argument("--demand_path", type=Path, default=Path("../data/Record.xlsx"))
    parser.add_argument("--hospital_path", type=Path, default=Path("../data/hospital.xlsx"))
    parser.add_argument("--ems_path", type=Path, default=Path("../data/EMS.xlsx"))
    parser.add_argument("--sigma", type=float, default=0.05)
    parser.add_argument(
        "--actor_init", choices=("original", "zero_layernorm", "gate"), default="original",
        help=("Actor-BERT residual for a new run: original, zero its final LayerNorm, or start a "
              "learned gate at zero. Full checkpoints restore their own residual."),
    )


def get_args():
    parser = argparse.ArgumentParser(description=__doc__)
    add_dispatch_args(parser)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--train_times", type=int, default=15, help="Legacy option")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--converge_epoch", type=int, default=10)
    parser.add_argument("--minimum_episode", type=int, default=900)
    parser.add_argument("--buffer_capacity", type=int, default=1500)
    parser.add_argument("--buffer_episode", type=int, default=20)
    parser.add_argument("--eval_episode", type=int, default=10)
    parser.add_argument("--epsilon", type=float, default=1.0, help="Legacy option")
    parser.add_argument("--epsilon_decay_rate", type=float, default=0.99, help="Legacy option")
    parser.add_argument("--epsilon_final", type=float, default=0.0005, help="Legacy option")
    parser.add_argument("--init_episode", type=int, default=0)
    parser.add_argument("--model_path", type=Path)
    parser.add_argument("--pretrain_model_path", type=Path)
    parser.add_argument("--entropy_rate", type=float, default=0.05)
    parser.add_argument("--actor_lr", type=float, default=1e-5)
    parser.add_argument("--critic_lr", type=float, default=1e-4)
    parser.add_argument("--critic_warmup_episodes", type=int, default=10)
    noise_group = parser.add_mutually_exclusive_group()
    noise_group.add_argument("--n_noise_pairs", type=int,
                             help="Gaussian noise pairs per actor state (default: 1, 0: one unpaired draw)")
    noise_group.add_argument("--no_antithetic", dest="n_noise_pairs", action="store_const",
                             const=0, help="alias for --n_noise_pairs 0")
    parser.set_defaults(n_noise_pairs=1)
    v_group = parser.add_mutually_exclusive_group()
    v_group.add_argument("--train_v", dest="train_v", action="store_true",
                         help="train the optional state-value baseline V(s)")
    v_group.add_argument("--no_train_v", dest="train_v", action="store_false",
                         help="keep V(s)=0")
    parser.set_defaults(train_v=False)
    parser.add_argument("--output_dir", type=Path, default=Path("runs/finetune"))
    parser.add_argument("--eval_stochastic", action="store_true")
    args = parser.parse_args()
    if args.n_noise_pairs < 0:
        parser.error("--n_noise_pairs must be nonnegative")
    if args.model_path is None and args.pretrain_model_path is None:
        args.pretrain_model_path = Path("pretrain.pth")
    return args


def validate_dispatch_args(args):
    if args.max_step < 1 or args.worker_num < 1 or args.njobs == 0:
        raise SystemExit("max_step and worker_num must be positive and njobs must be nonzero")
    if not 0 < args.demand_sample_rate <= 1:
        raise SystemExit("--demand_sample_rate must be in (0, 1]")
    if not math.isfinite(args.sigma) or args.sigma <= 0:
        raise SystemExit("--sigma must be finite and positive")
    paths = [args.zone_table_path, args.demand_path, args.hospital_path, args.ems_path]
    if args.model_path is not None:
        paths.append(args.model_path)
    if args.pretrain_model_path is not None:
        path = args.pretrain_model_path
        paths.extend([path, path.with_name("ViT_" + path.name)])
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise SystemExit("Missing ambulance inputs:\n  " + "\n  ".join(missing))


def run_episode(worker, platform, demand, args, reward_func, episode, *, hour, training, stochastic):
    import numpy as np
    import tqdm

    worker.reset(train=training)
    platform.reset(discount_factor=args.gamma)
    demand.reset(
        day=args.day, hour=hour, p_sample=args.demand_sample_rate,
        wait_time=args.order_max_wait_time, compression=args.compression,
        max_step=args.max_step,
    )
    order_count = len(demand.filtered_demand)
    for step in tqdm.tqdm(range(args.max_step)):
        assignment, orders = worker.observe(demand.current_demand, step, stochastic=stochastic)
        feedback = platform.feedback(
            worker.observe_space, worker.current_orders, worker.current_order_num,
            assignment, orders, args.order_threshold, reward_func, step,
        )
        *route_updates, assignment, reward = feedback
        worker.update(
            *route_updates, reward, assignment, orders, step == args.max_step - 1, episode,
        )
        demand.pickup([order for order in assignment if order is not None])
        demand.update()

    served = platform.Pickup_Num
    return {
        "orders": order_count,
        "reward": platform.Total_Reward,
        "served": served,
        "delivery": np.mean(worker.Pass_Travel_Time) if worker.Pass_Travel_Time else float("nan"),
        "finished": len(worker.Pass_Travel_Time),
        "pickup": platform.Pickup_Time / served if served else float("nan"),
        "confirmation": platform.Confirmation_Time / served if served else float("nan"),
    }


def training_metrics(result):
    return (
        "Reward: {reward} , Served Order: {served} , Delivery Time: {delivery} , "
        "Finished Order: {finished} , Pickup Time: {pickup} , "
        "Confirmation Time: {confirmation}"
    ).format(**result)


def log_result(path, line):
    print(line, flush=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")


def main():
    args = get_args()
    validate_dispatch_args(args)
    if not math.isfinite(args.entropy_rate) or args.entropy_rate < 0:
        raise SystemExit("--entropy_rate must be finite and non-negative")
    if (args.batch_size < 1 or args.eval_episode < 1 or args.critic_warmup_episodes < 0
            or args.buffer_capacity < 1 or args.buffer_episode < 0):
        raise SystemExit("Invalid training batch, replay, evaluation or warm-up settings")

    import numpy as np
    import torch

    from ma2sa.Order_Env import Demand
    from ma2sa.Platform import Platform, reward_func_generator
    from ma2sa.Worker import Buffer, Worker

    output = args.output_dir
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"Output directory already has a run: {output}")
    device = torch.device(f"cuda:{args.cuda}" if torch.cuda.is_available() and not args.cpu else "cpu")

    platform = Platform(discount_factor=args.gamma, njobs=args.njobs)
    demand = Demand(demand_path=args.demand_path)
    buffer = Buffer(capacity=args.buffer_capacity, episode_capacity=args.buffer_episode)
    worker = Worker(
        buffer, lr=args.lr, gamma=args.gamma, max_step=args.max_step, num=args.worker_num,
        device=device, zone_table_path=args.zone_table_path,
        hospital_table_path=args.hospital_path, EMS_table=args.ems_path, model_path=args.model_path,
        njobs=args.njobs, bi_direction=args.bi_direction, dropout=args.dropout,
        compression=args.compression, pretrain_model_path=args.pretrain_model_path,
        sigma=args.sigma, train_v=args.train_v,
        actor_lr=args.actor_lr, critic_lr=args.critic_lr,
        entropy_rate=args.entropy_rate, actor_init=args.actor_init,
    )
    reward_func = reward_func_generator(args.reward_parameter, args.order_threshold)
    output.mkdir(parents=True, exist_ok=True)
    print(
        f"MA2SA | maximum-cardinality dispatch | Gaussian sigma={args.sigma} | "
        f"row entropy rate={args.entropy_rate} | "
        f"actor noise pairs={args.n_noise_pairs} | "
        f"actor initialization={args.actor_init if args.model_path is None else 'checkpoint'} | "
        f"train_v={args.train_v} | deterministic evaluation | "
        f"device={device} | bi_direction={worker.bi_direction} | output={output.resolve()}",
        flush=True,
    )

    best_reward = float("-inf")
    no_improvement = 0
    episode = args.init_episode
    decisions = 0
    while True:
        episode += 1
        result = run_episode(
            worker, platform, demand, args, reward_func, episode,
            hour=args.hour, training=True, stochastic=True,
        )
        # Retain the original critic update count, but train after collection
        # so one actor policy generates the entire episode.
        previous = decisions
        decisions += args.max_step
        critic_updates = (decisions // 4 - previous // 4) - (decisions // 12 - previous // 12)
        critic_losses = [worker.train_critic(args.batch_size) for _ in range(critic_updates)]
        actor_loss = (
            worker.train_actor(args.batch_size, n_noise_pairs=args.n_noise_pairs)
            if episode > args.critic_warmup_episodes else None
        )
        critic_loss = float(np.mean(critic_losses)) if critic_losses else float("nan")
        if any(loss is not None for loss in critic_losses) or actor_loss is not None:
            worker.update_target()
            worker.critic_schedule.step()
            if actor_loss is not None:
                worker.actor_schedule.step()
        log_result(
            output / "train.txt",
            f"Epoch {episode} | {training_metrics(result)} , Critic Loss: {critic_loss} , Actor Loss: {actor_loss}",
        )
        worker.save(output / "latest.pth")

        if episode % args.eval_episode == 0:
            result = run_episode(
                worker, platform, demand, args, reward_func, episode,
                hour=args.hour, training=False, stochastic=False,
            )
            reward = result["reward"]
            log_result(output / "eval.txt", f"Eval {episode} | {training_metrics(result)}")
            if args.eval_stochastic:
                result = run_episode(
                    worker, platform, demand, args, reward_func, episode,
                    hour=args.hour, training=False, stochastic=True,
                )
                log_result(output / "eval_stochastic.txt", f"Eval {episode} | {training_metrics(result)}")
            if reward > best_reward:
                best_reward = reward
                no_improvement = 0
                worker.save(output / "best.pth")
            else:
                no_improvement += 1
            if episode == args.minimum_episode:
                no_improvement = 0
            if episode >= args.minimum_episode and no_improvement >= args.converge_epoch:
                break


if __name__ == "__main__":
    main()
