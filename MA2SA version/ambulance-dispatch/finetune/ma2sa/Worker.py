import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from scipy.spatial import KDTree
from transformers import BertConfig

from .matching import sample_matching
from .model import AC_BERT
from .osrm import TSP_route


def checkpoint_direction(state, prefix=""):
    key = prefix + "worker_net.lstm.fc.layers.0.weight"
    if key not in state:
        raise ValueError(f"Checkpoint is missing {key}")
    shape = tuple(state[key].shape)
    if shape == (64, 128):
        return True
    if shape == (64, 64):
        return False
    raise ValueError(f"Unsupported history encoder shape in checkpoint: {shape}")


class Buffer():
    def __init__(self,capacity = 1e5, episode_capacity = 10):
        super().__init__()
        self.reset(capacity, episode_capacity)

    def reset(self, capacity = None, episode_capacity = None):
        if capacity is not None:
            self.capacity = capacity
            self.episode_capacity = episode_capacity

        self.num = 0

        self.worker_state = []
        self.order_state = []
        self.order_num = []
        self.pooling_order = []
        self.action = []

        self.worker_state_next = []
        self.order_state_next = []
        self.order_num_next = []
        self.pooling_order_next = []
        self.action_next = []

        self.reward = []

        self.episode = []

        self.img = []
        self.img_next = []

    def append(self, experience, episode=0):
        if self.num > 0 and self.episode[0]<episode-self.episode_capacity:
            episode_np = np.array(self.episode)
            old_record_num = len(episode_np[episode_np<(episode-self.episode_capacity)])
            self.num -= old_record_num
            self.worker_state = self.worker_state[old_record_num:]
            self.order_state = self.order_state[old_record_num:]
            self.order_num = self.order_num[old_record_num:]
            self.pooling_order = self.pooling_order[old_record_num:]
            self.action = self.action[old_record_num:]
            self.worker_state_next = self.worker_state_next[old_record_num:]
            self.order_state_next = self.order_state_next[old_record_num:]
            self.order_num_next = self.order_num_next[old_record_num:]
            self.pooling_order_next = self.pooling_order_next[old_record_num:]
            self.action_next = self.action_next[old_record_num:]
            self.reward = self.reward[old_record_num:]
            self.episode = self.episode[old_record_num:]
            self.img = self.img[old_record_num:]
            self.img_next = self.img_next[old_record_num:]
            if self.episode and self.episode[0]<episode-self.episode_capacity:
                print("Buffer Error!")
                exit(-1)
        if self.num == self.capacity:
            self.worker_state = self.worker_state[1:]
            self.order_state = self.order_state[1:]
            self.order_num = self.order_num[1:]
            self.pooling_order = self.pooling_order[1:]
            self.action = self.action[1:]
            self.worker_state_next = self.worker_state_next[1:]
            self.order_state_next = self.order_state_next[1:]
            self.order_num_next = self.order_num_next[1:]
            self.pooling_order_next = self.pooling_order_next[1:]
            self.action_next = self.action_next[1:]
            self.reward = self.reward[1:]
            self.episode = self.episode[1:]
            self.img = self.img[1:]
            self.img_next = self.img_next[1:]
        else:
            self.num+=1

        state, action, reward, state_next, action_next = experience

        self.worker_state.append(torch.from_numpy(state[0]))
        self.order_state.append(torch.from_numpy(state[1]))
        self.order_num.append(torch.from_numpy(state[2]))
        self.pooling_order.append(torch.from_numpy(state[3]))
        self.img.append(torch.from_numpy(state[4]))
        self.action.append(torch.tensor(action))
        if action_next is not None:
            self.worker_state_next.append(torch.from_numpy(state_next[0]))
            self.order_state_next.append(torch.from_numpy(state_next[1]))
            self.order_num_next.append(torch.from_numpy(state_next[2]))
            self.pooling_order_next.append(torch.from_numpy(state_next[3]))
            self.img_next.append(torch.from_numpy(state_next[4]))
            self.action_next.append(torch.tensor(action_next))
        else:
            self.worker_state_next.append(state_next[0])
            self.order_state_next.append(state_next[1])
            self.order_num_next.append(state_next[2])
            self.pooling_order_next.append(state_next[3])
            self.img_next.append(state_next[4])
            self.action_next.append(action_next)
        # self.reward.append(reward)

        self.reward.append(reward/10)

        self.episode.append(episode)


    def sample(self,size):
        if size>self.num:
            size = self.num

        indices = np.random.randint(0, self.num, size=size)
        # indices = np.random.choice(self.num, size, replace=False)

        # priority = np.array(self.episode)
        # priority = priority - np.min(priority) + 1
        # probabilities = np.array(priority) / np.sum(priority)
        # # indices = np.random.choice(self.num, size, p=probabilities)
        # indices = np.random.choice(self.num, size, p=probabilities, replace=False)

        worker_state = [self.worker_state[i] for i in indices]
        order_state = [self.order_state[i] for i in indices]
        order_num = [self.order_num[i] for i in indices]
        pool_order = [self.pooling_order[i] for i in indices]
        action = [self.action[i] for i in indices]
        worker_state_next = [self.worker_state_next[i] for i in indices]
        order_state_next = [self.order_state_next[i] for i in indices]
        order_num_next = [self.order_num_next[i] for i in indices]
        pool_order_next = [self.pooling_order_next[i] for i in indices]
        action_next = [self.action_next[i] for i in indices]
        reward = [self.reward[i] for i in indices]

        img = [self.img[i] for i in indices]
        img_next = [self.img_next[i] for i in indices]

        # reward_mean = np.mean(self.reward)
        # reward_std = np.std(self.reward) + 1e-8
        # reward = [(self.reward[i]-reward_mean)/reward_std for i in indices]

        return img, worker_state, order_state, order_num, pool_order, action, reward, img_next, worker_state_next, order_state_next, order_num_next, pool_order_next, action_next

def norm(order_state, worker_state, history_order_state, lat_min = 40.50817, lat_max = 40.90002, lon_min = -74.24254, lon_max = -73.67979, simulation_time = 60, max_capacity = 3):

    lat_range = lat_max - lat_min
    lon_range = lon_max - lon_min

    if isinstance(order_state, torch.Tensor):
        worker_state, history_order_state, order_state = worker_state.clone(), history_order_state.clone(), order_state.clone()
    else:
        worker_state, history_order_state, order_state = worker_state.copy(), history_order_state.copy(), order_state.copy()

    # 1. lat & lon
    order_state[:,0] = (order_state[:,0] - lat_min) / lat_range
    order_state[:,2] = (order_state[:,2] - lat_min) / lat_range


    order_state[:,1] = (order_state[:,1] - lon_min) / lon_range
    order_state[:,3] = (order_state[:,3] - lon_min) / lon_range

    worker_state[:,0] = (worker_state[:,0] - lat_min) / lat_range
    worker_state[:,1] = (worker_state[:,1] - lon_min) / lon_range
    worker_state[:, 6] = (worker_state[:, 6] - lat_min) / lat_range
    worker_state[:, 7] = (worker_state[:, 7] - lon_min) / lon_range

    history_order_state[:,:,0] = (history_order_state[:,:,0] - lat_min) / lat_range * (history_order_state[:,:,0] != 0)
    history_order_state[:,:,1] = (history_order_state[:,:,1] - lon_min) / lon_range * (history_order_state[:,:,1] != 0)

    # 2. time
    worker_state[:, 3] = worker_state[:, 3] / simulation_time
    worker_state[:, 5] = worker_state[:, 5] / simulation_time
    order_state[:,4] = order_state[:,4] / simulation_time

    history_order_state[:,:,2] = history_order_state[:,:,2] / simulation_time
    history_order_state[:,:,3] = history_order_state[:,:,3] / simulation_time
    history_order_state[:,:,4] = history_order_state[:,:,4] / simulation_time

    # 3. capacity
    worker_state[:, 2] = worker_state[:, 2] / max_capacity

    # 4. type
    order_state[:,5] = order_state[:,5] / 8


    return order_state, worker_state, history_order_state


def img_norm(img):
    if isinstance(img, torch.Tensor):
        img = img.clone()
    else:
        img = img.copy()

    img[:,2:] = img[:,2:] / 10

    return img


class Worker:
    def __init__(
        self, buffer, lr=0.0001, gamma=0.99, max_step=60, num=400,
        device=None, zone_table_path="./data/NY_dic.pkl",
        hospital_table_path="./data/hospital.xlsx", EMS_table="./data/EMS.xlsx",
        model_path=None, njobs=24, bi_direction=True, dropout=0.0,
        compression=False, pretrain_model_path=None, sigma=0.05, *,
        train_v=True, actor_lr=None, critic_lr=None, entropy_rate=0.05,
        actor_init="original",
    ):
        self.buffer = buffer

        self.gamma = gamma
        self.device = device
        self.max_step = max_step
        self.num = num
        self.sigma = sigma
        self.entropy_rate = entropy_rate

        pretrained = None
        model_state = None
        if pretrain_model_path is not None:
            pretrained = torch.load(pretrain_model_path, map_location="cpu", weights_only=True)
            bi_direction = checkpoint_direction(pretrained)
        if model_path is not None:
            model_state = torch.load(model_path, map_location="cpu", weights_only=True)
            model_direction = checkpoint_direction(model_state, "assignment_net.")
            if pretrained is not None and model_direction != bi_direction:
                raise ValueError("Full-model and pretrained checkpoints use different history encoders")
            bi_direction = model_direction
            # Full checkpoints already encode the residual and its learned gate.
            actor_init = "gate" if "actor_gate" in model_state else "original"
        self.bi_direction = bi_direction

        self.go_back= not compression
        self.hospital = pd.read_excel(hospital_table_path, usecols=["lat","lng"]).to_numpy()
        self.EMS = pd.read_excel(EMS_table, usecols=["lat","lng"]).to_numpy()
        self.hospital_tree = KDTree(self.hospital)

        with open(zone_table_path, 'rb') as f:
            self.zone_dic = pickle.load(f)
        self.coordinate_lookup_lat = np.array(self.zone_dic["centroid_lat"])
        self.coordinate_lookup_lon = np.array(self.zone_dic["centroid_lon"])

        max_len = 1000
        bertconfig_actor = BertConfig(max_position_embeddings=max_len, hidden_size=64, intermediate_size=256, num_hidden_layers=3, num_attention_heads=4, position_embedding_type="none")
        bertconfig_critic = BertConfig(max_position_embeddings=400, hidden_size=128, intermediate_size=512, num_hidden_layers=3, num_attention_heads=4, position_embedding_type="none")
        bertconfig =  BertConfig(max_position_embeddings=len(self.coordinate_lookup_lat), hidden_size=64, intermediate_size=256, num_hidden_layers=3, num_attention_heads=4, position_embedding_type="none")
        vit_config = {"bertconfig":bertconfig,"input_dim":11,"hidden_dim":64}

        model_options = dict(
            state_size=8, history_order_size=5, current_order_size=6, hidden_dim=64,
            agent_num=1000, bi_direction=bi_direction, dropout=dropout, actor_init=actor_init,
        )
        self.AC_training = AC_BERT(vit_config, bertconfig_actor, bertconfig_critic, **model_options).to(device)
        self.AC_target = AC_BERT(vit_config, bertconfig_actor, bertconfig_critic, **model_options).to(device)

        self.lat_min = 40.50817
        self.lat_max = 40.90002
        self.lon_min = -74.24254
        self.lon_max = -73.67979
        self.lon_range, self.lat_range = self.lon_max-self.lon_min, self.lat_max-self.lat_min


        if pretrained is not None:
            self.load_pretrain(pretrain_model_path, pretrained)
        if model_state is not None:
            self.load(model_state)
        for param in self.AC_target.parameters():
            param.requires_grad = False
        self.AC_target.eval()
        print('Platform total parameters:', sum(p.numel() for p in self.AC_training.parameters() if p.requires_grad))
        self.update_target(tau=1.0)

        self.baseline = None
        if train_v:
            # The head starts at zero. Its temporary random initialization
            # must not change the policy's subsequent Gaussian draws.
            with torch.random.fork_rng(devices=[]):
                self.baseline = torch.nn.Linear(64, 1, device="cpu").to(device)
            torch.nn.init.zeros_(self.baseline.weight)
            torch.nn.init.zeros_(self.baseline.bias)
        self.actor_lr = lr if actor_lr is None else actor_lr
        self.critic_lr = lr if critic_lr is None else critic_lr
        if self.actor_lr <= 0 or self.critic_lr <= 0:
            raise ValueError("actor and critic learning rates must be positive")
        self.actor_parameters = list(self.AC_training.parameters())
        self.critic_parameters = (
            list(self.AC_training.bert_critic1.parameters())
            + list(self.AC_training.critic1.parameters())
            + list(self.AC_training.bert_critic2.parameters())
            + list(self.AC_training.critic2.parameters())
        )
        if self.baseline is not None:
            self.actor_parameters += list(self.baseline.parameters())
        self.critic_optimizer = torch.optim.Adam(self.critic_parameters, lr=self.critic_lr, weight_decay=0)
        self.actor_optimizer = torch.optim.Adam(self.actor_parameters, lr=self.actor_lr, weight_decay=0)
        self.critic_schedule = torch.optim.lr_scheduler.ExponentialLR(self.critic_optimizer, gamma=0.99)
        self.actor_schedule = torch.optim.lr_scheduler.ExponentialLR(self.actor_optimizer, gamma=0.99)

        self.njobs = njobs

        self.reset()

    def save(self, path):
        torch.save(self.AC_training.state_dict(), path)

    def load(self, state):
        state = state.copy()
        # Older checkpoints saved unused BERT embedding tables.
        for prefix in ("ViT.vit", "bert_actor", "bert_critic1", "bert_critic2"):
            state.pop(f"{prefix}.embeddings.word_embeddings.weight", None)
            state.pop(f"{prefix}.embeddings.position_embeddings.weight", None)
        self.AC_training.load_state_dict(state)

    def load_pretrain(self, path, state):
        path = Path(path)
        self.AC_training.assignment_net.load_state_dict(state)
        vit_path = path.with_name("ViT_" + path.name)
        vit_state = torch.load(vit_path, map_location="cpu", weights_only=True)
        vit_state.pop("vit.embeddings.word_embeddings.weight", None)
        vit_state.pop("vit.embeddings.position_embeddings.weight", None)
        self.AC_training.ViT.load_state_dict(vit_state)

    def update_target(self, tau=0.005):
        for target_param, train_param in zip(self.AC_target.parameters(), self.AC_training.parameters()):
            target_param.data.copy_(tau * train_param.data + (1.0 - tau) * target_param.data)

    def reset(self, capacity=1, train=True):
        self.AC_training.eval()
        self.is_train = train
        self.actor_states = []
        '''
        observation space
        0,1: current lat,lon (required to be normalized before inputting to the network, following lat and lon remain same)
        2: remaining order place
        3: remaining picking time
        4: state -- 0 allows to pick up new orders, 1 does not (because picking up the order that doesn't allow pooling or the capacity is full)
        5: current time
        6,7: original lat,lon
        '''
        self.observe_space = np.zeros([self.num, 8])
        self.observe_space[:,2] = capacity
        '''
        current orders
        0,1: drop-off lat,lon
        2: remaining transportation time (approximated)
        3: total transportation time (approximated)
        4: detour time (current)
        '''
        self.current_orders = np.zeros([self.num, capacity, 5])
        self.current_order_num = np.zeros([self.num])

        # allocate a initial location randomly from valid zone
        random_integers = np.random.randint(0, self.EMS.shape[0], size=(self.num))
        self.observe_space[:, 0:2] = self.EMS[random_integers]
        self.observe_space[:, 6:8] = self.EMS[random_integers]

        # some records for simulation
        self.travel_route = [[] for _ in range(self.num)]
        self.travel_time = [[] for _ in range(self.num)]
        self.experience = []
        self.Pass_Travel_Time = []
        self.Detour_Time = []


        self.img = np.zeros([len(self.coordinate_lookup_lat),11])
        self.img[:, 0] = self.coordinate_lookup_lat
        self.img[:, 1] = self.coordinate_lookup_lon
        self.img[:, 0] = (self.img[:,0] - self.lat_min) / self.lat_range
        self.img[:, 1] = (self.img[:,1] - self.lon_min) / self.lon_range
        self.tree = KDTree(self.img[:, :2])


    @torch.no_grad()
    def observe(self, order, current_time, *, stochastic=False):
        minute = order['minute']
        call_type = order['INITIAL_SEVERITY_LEVEL_CODE']

        plat, plon = np.array(order['lat']), np.array(order['lng'])
        p = np.vstack((plat, plon)).T
        _, indices = self.hospital_tree.query(p)
        d = self.hospital[indices]
        minute = np.array(minute).reshape(-1, 1)
        call_type = np.array(call_type).reshape(-1, 1)

        order = np.concatenate([p, d, minute, call_type], axis=-1)


        self.observe_space[:,5] = current_time

        # 0. construct image
        order_lat = order[:,0]
        order_lon = order[:,1]
        worker_lat = self.observe_space[:,0]
        worker_lon = self.observe_space[:,1]
        order_lat = (order_lat - self.lat_min) / self.lat_range
        order_lon = (order_lon - self.lon_min) / self.lon_range
        worker_lat = (worker_lat - self.lat_min) / self.lat_range
        worker_lon = (worker_lon - self.lon_min) / self.lon_range
        order_cor = np.column_stack((order_lat, order_lon))
        worker_cor = np.column_stack((worker_lat, worker_lon))
        _, order_pos = self.tree.query(order_cor)
        _, worker_pos = self.tree.query(worker_cor)
        worker_available = self.observe_space[:,4]
        worker_seat = self.observe_space[:,2]
        self.img[:,5:] = self.img[:,2:-3]
        self.img[:,2:5] = 0
        np.add.at(self.img[:,2], (order_pos.astype(int)), 1)
        np.add.at(self.img[:,3], (worker_pos[worker_available==0].astype(int)), 1)
        np.add.at(self.img[:,4], (worker_pos.astype(int)), worker_seat)
        img = torch.tensor(self.img).to(self.device)
        img = img_norm(img)


        state = (
            img,
            torch.as_tensor(self.observe_space.copy()),
            torch.as_tensor(self.current_orders.copy()),
            torch.as_tensor(self.current_order_num.copy()),
            torch.as_tensor(order),
        )
        embedding, available = self._encode(self.AC_training, *state)
        utilities = self.AC_training.matching_utilities(embedding, self.num)
        assignment, _ = sample_matching(
            utilities, available, self.sigma if stochastic else 0.0
        )
        if stochastic and self.is_train:
            self.actor_states.append((current_time, state))
        return assignment, order

    def _encode(self, model, img, worker_state, history, history_count, orders):
        worker_state = worker_state.to(self.device)
        orders, drivers, history = norm(
            orders.to(self.device), worker_state, history.to(self.device)
        )
        embedding = model.encode(
            img.to(self.device).float(), orders, drivers, history, history_count.to(self.device)
        )
        return embedding, worker_state[:, 4] == 0

    def _action_tensor(self, assignment):
        return torch.tensor(
            [-1 if order is None else order for order in assignment],
            device=self.device,
            dtype=torch.long,
        )

    @staticmethod
    def _assigned_row_entropy(utilities, assignment):
        # Select rows using this draw's assignment and score all real calls in each row.
        assigned_rows = [
            row for row, order in enumerate(assignment) if order is not None
        ]
        if not assigned_rows:
            return utilities.new_zeros(())
        assigned_utilities = utilities[assigned_rows]
        row_log_probs = torch.log_softmax(assigned_utilities, dim=1)
        row_probs = row_log_probs.exp()
        return -(row_probs * row_log_probs).sum(dim=1).mean()

    @torch.enable_grad()
    def train_critic(self, batch_size):
        if self.buffer.num == 0:
            return None
        batch = self.buffer.sample(batch_size)
        self.critic_optimizer.zero_grad(set_to_none=True)
        total = 0.0
        for sample in zip(*batch):
            img, drivers, history, count, orders, action, reward, img_next, drivers_next, history_next, count_next, orders_next, action_next = sample
            with torch.no_grad():
                # Critic updates cannot change the current rollout policy.
                embedding, _ = self._encode(
                    self.AC_training, img_norm(img), drivers, history, count, orders
                )
                target = reward
                # Buffer encodes terminal states by action_next=None. An
                # step without a dispatch can still be nonterminal.
                if action_next is not None:
                    next_embedding, available = self._encode(
                        self.AC_target, img_norm(img_next), drivers_next,
                        history_next, count_next, orders_next,
                    )
                    utilities = self.AC_target.matching_utilities(next_embedding, self.num)
                    next_assignment, _ = sample_matching(utilities, available, self.sigma)
                    q1, q2 = self.AC_target.criticize(
                        next_embedding, self._action_tensor(next_assignment)
                    )
                    target = reward + self.gamma * torch.minimum(q1, q2)
            q1, q2 = self.AC_training.criticize(
                embedding, action.to(self.device)
            )
            loss = ((q1 - target).square() + (q2 - target).square()).mean() / len(batch[0])
            loss.backward()
            total += float(loss.detach())
        self._step_critic()
        return total

    @torch.enable_grad()
    def train_actor(self, batch_size, antithetic=True, *, n_noise_pairs=None):
        # Keep the original keyword usable with existing training scripts.
        if n_noise_pairs is None:
            n_noise_pairs = int(antithetic)
        if n_noise_pairs < 0:
            raise ValueError("n_noise_pairs must be nonnegative")
        states, self.actor_states = self.actor_states, []
        if not states:
            return None
        indices = np.random.choice(len(states), size=min(batch_size, len(states)), replace=False)
        self.actor_optimizer.zero_grad(set_to_none=True)
        total = 0.0
        updated = False
        # cuDNN LSTM backward needs training mode. These recurrent modules
        # have one layer, so their outputs have no recurrent dropout.
        for module in self.AC_training.assignment_net.worker_net.lstm.modules():
            if isinstance(module, torch.nn.LSTM):
                module.train()
        try:
            for index in indices:
                step, state = states[index]
                embedding, available = self._encode(self.AC_training, *state)
                utilities = self.AC_training.matching_utilities(embedding, self.num)
                value = None
                if self.baseline is not None:
                    feature = embedding[0, :self.num].detach().mean(dim=0)
                    value = self.baseline(feature)

                losses = []
                for _ in range(max(1, n_noise_pairs)):
                    if n_noise_pairs and self.sigma:
                        noise = torch.randn_like(utilities)
                        draws = (noise, -noise)
                    else:
                        draws = (None,)
                    for noise in draws:
                        assignment, score = sample_matching(
                            utilities, available, self.sigma, noise=noise
                        )
                        if score is None:
                            break
                        with torch.no_grad():
                            q, _ = self.AC_training.criticize(
                                embedding, self._action_tensor(assignment)
                            )
                        advantage = q.detach()
                        value_loss = 0.0
                        if value is not None:
                            advantage = advantage - value.detach()
                            value_loss = (value - q.detach()).square()
                        actor_loss = -advantage * score * self.gamma ** step
                        if self.entropy_rate:
                            actor_loss = actor_loss - self.entropy_rate * self._assigned_row_entropy(
                                utilities, assignment
                            )
                        losses.append((actor_loss + value_loss).mean())
                    if not losses:
                        break
                if not losses:
                    continue
                loss = torch.stack(losses).mean() / len(indices)
                # Backpropagate per state to avoid retaining a batch of BERT graphs.
                loss.backward()
                total += float(loss.detach())
                updated = True
        finally:
            self.AC_training.eval()
        if updated:
            self._step_actor()
            return total
        return None

    def _step_critic(self):
        torch.nn.utils.clip_grad_norm_(self.critic_parameters, 1.0, error_if_nonfinite=True)
        self.critic_optimizer.step()

    def _step_actor(self):
        torch.nn.utils.clip_grad_norm_(self.actor_parameters, 1.0, error_if_nonfinite=True)
        self.actor_optimizer.step()

    def update(self, feedback_table, new_route_table ,new_route_time_table ,new_remaining_time_table ,new_total_travel_time_table, new_detour_table, reward, assignment_table, assignment_state, final_step=False, episode=1):
        if self.is_train:
            # Serial joblib workers can mutate the observation arrays in place.
            state = [self.observe_space.copy(), self.current_orders.copy(),
                     self.current_order_num.copy(), assignment_state, self.img.copy()]
        results = Parallel(n_jobs=self.njobs)(
            delayed(single_update)(self.observe_space[i], self.current_orders[i], self.current_order_num[i], self.travel_route[i], self.travel_time[i], feedback_table[i], new_route_table[i], new_route_time_table[i], new_remaining_time_table[i], new_total_travel_time_table[i], new_detour_table[i], self.go_back)
            for i in range(self.num))
        if self.is_train:
            assignment_table = [-1 if x is None else x for x in assignment_table]
            action = assignment_table
            self.experience.append(state)
            self.experience.append(action)
            if len(self.experience) == 5:
                self.buffer.append(self.experience,episode)
                self.experience = [state, action, reward]
            else:
                self.experience.append(reward)
            if final_step and len(self.experience)>0:
                self.experience.append([None,None,None,None,None])
                self.experience.append(None)
                self.buffer.append(self.experience,episode)

        for i in range(len(results)):
            self.observe_space[i], self.current_orders[i], self.current_order_num[i], self.travel_route[i], \
            self.travel_time[i] = results[i][0], results[i][1], results[i][2], results[i][3], results[i][4]
            if results[i][5] is not None:
                self.Pass_Travel_Time.extend(results[i][5].tolist())
                self.Detour_Time.extend(results[i][6].tolist())


def single_update(observe_space, current_orders, current_orders_num, current_travel_route, current_travel_time, feedback, new_route ,new_route_time, new_remaining_time, new_total_travel_time, new_detour_table, go_back):
    finished_order_time = None
    finished_order_detour = None
    current_orders_num = int(current_orders_num)

    if feedback is not None:
        new_order_state = feedback[0][3]
        pickup_time = feedback[2]

        # update state
        observe_space[0] = new_order_state[0]  # plat
        observe_space[1] = new_order_state[1]  # plon
        observe_space[2] -= 1  # remaining seat
        observe_space[3] = pickup_time  # pickup time
        observe_space[4] = 1  # update to picking up state
        current_travel_route, current_travel_time = new_route, new_route_time
        current_orders[:current_orders_num + 1, 2], current_orders[:current_orders_num + 1, 3], current_orders[:current_orders_num + 1, 4] = new_remaining_time, new_total_travel_time, new_detour_table
        current_orders[current_orders_num, 0], current_orders[current_orders_num, 1] = new_order_state[2], new_order_state[3]  # dlat,dlon (new orders)
        current_orders_num += 1

    # simulate 1 min
    step = 1  # 1min
    if observe_space[3] != 0:  # pick up
        if observe_space[3] > step:
            observe_space[3] -= step
            step = 0
        else:  # finish picking up
            step -= observe_space[3]
            observe_space[3] = 0
            if observe_space[2] != 0:  # have available seat
                observe_space[4] = 0 # update state to available

    if step > 0 and (current_orders_num != 0 or len(current_travel_time) != 0):
        step_minute = step
        step = step * 60
        for i in range(len(current_travel_time)):
            if step >= current_travel_time[i]:
                step -= current_travel_time[i]
            else:
                current_travel_time[i] -= step
                current_travel_time = current_travel_time[i:]
                current_travel_route = current_travel_route[i:]
                observe_space[0], observe_space[1] = current_travel_route[0][1], current_travel_route[0][0]  # lat, lon
                break
            if i == len(current_travel_time) - 1:  # finish all orders
                observe_space[0], observe_space[1] = current_travel_route[-1][1], current_travel_route[-1][0]  # lat, lon
                current_travel_time = []
                current_travel_route = []
                if current_orders_num == 0:
                    observe_space[0], observe_space[1] = observe_space[6], observe_space[7]
                    observe_space[4] = 0
        current_orders[:current_orders_num, 2] -= step_minute  # update remaining time

        # delete finished orders
        drop_index = np.zeros(current_orders.shape[0])
        drop_index[:current_orders_num] = (current_orders[:current_orders_num, 2] <= 0)
        drop_num = np.sum(drop_index)
        if drop_num > 0:
            current_orders_num -= drop_num
            observe_space[2] += drop_num

            if current_orders_num == 0:
                if go_back:
                    # Continue as a return-only route. It is advanced by the
                    # same travel loop above and keeps the vehicle unavailable.
                    current_travel_route, current_travel_time, _, _ = TSP_route(
                        (observe_space[0], observe_space[1]),
                        [(observe_space[6], observe_space[7])],
                    )
                    observe_space[3] = 0
                    if len(current_travel_route) != len(current_travel_time) + 1:
                        # OSRM failures can supply a zero-time leg without geometry.
                        logging.getLogger(__name__).warning(
                            "No valid EMS return route. Ambulance remains at its last position."
                        )
                        current_travel_route, current_travel_time = [], []
                        observe_space[4] = 0
                    elif any(current_travel_time):
                        observe_space[4] = 1
                    else:
                        observe_space[0], observe_space[1] = observe_space[6], observe_space[7]
                        current_travel_route, current_travel_time = [], []
                        observe_space[4] = 0
                else:
                    observe_space[4] = 0
                    current_travel_route, current_travel_time = [], []

            drop_index = drop_index.astype(bool)
            finished_orders = current_orders[drop_index]
            current_orders = current_orders[~drop_index]
            fill_matrix = np.zeros_like(finished_orders)
            current_orders = np.concatenate([current_orders, fill_matrix], axis=0)
            finished_order_time = finished_orders[:, 3]
            finished_order_detour = finished_orders[:, 4]

    return observe_space, current_orders, current_orders_num, current_travel_route, current_travel_time, finished_order_time, finished_order_detour

