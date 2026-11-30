"""General (non-economic) Resource-Coupled Multi-Entity RL and Discrete Wide Markets.

Implements the exact casting of Resource-Coupled Multi-Entity MDPs into Wide Markets
(Lagrangian decomposition of weakly coupled MDPs), plus five general RL benchmarks:
  1. MultiRobotGridworldMDP       (spatial navigation with walls, K=1..4 robots)
  2. ContestedDockGridworldMDP    (spatial navigation + shared unit-capacity docks)
  3. MultiServerQueueMDP          (stochastic arrivals, heterogeneous queues & servers)
  4. MultiStackBlocksWorldMDP     (Baum's Blocks World scaled to K parallel stacks)
  5. StagHuntGridworldMDP         (non-convex coordination failure mode + Coasean firm)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence
import numpy as np

from .clearing import AgentBid, QuasilinearFisherClearing
from .mdp import MDP


# ---------------------------------------------------------------------------
# Base Resource-Coupled Multi-Entity MDP interface
# ---------------------------------------------------------------------------


class ResourceCoupledMDP(MDP):
    """General discrete multi-entity MDP coupled by R shared renewable resources.

    State: tuple of K entity local states (u_0, ..., u_{K-1}).
    Action (joint): tuple of K local actions (a_0, ..., a_{K-1}).
    Shared resources: capacity vector C in R_{>=0}^R refreshed each step.
    Local action a_k from u_k consumes resource_demand(k, u_k, a_k) in R_{>=0}^R.
    """

    def __init__(self, num_entities: int, num_resources: int, gamma: float = 0.9):
        super().__init__(gamma=gamma)
        self.num_entities = int(num_entities)
        self.num_resources = int(num_resources)

    def reset(self, rng: np.random.Generator | None = None) -> tuple[Any, ...]:
        raise NotImplementedError

    def resource_capacities(self, state: tuple[Any, ...]) -> np.ndarray:
        """Return available shared resource capacities C in R_{>=0}^R at ``state``."""
        return np.zeros(self.num_resources, dtype=float)

    def local_actions(self, k: int, local_state: Any) -> list[Any]:
        """Return valid local actions for entity k at ``local_state``."""
        raise NotImplementedError

    def fallback_action(self, k: int, local_state: Any) -> Any:
        """Resource-free fallback action (e.g. Stay/Wait) if a contested resource is exhausted."""
        return self.local_actions(k, local_state)[-1]

    def resource_demand(self, k: int, local_state: Any, action: Any) -> np.ndarray:
        """Return resource demand vector d_{k}(u_k, a_k) in R_{>=0}^R."""
        return np.zeros(self.num_resources, dtype=float)

    def step_entities(
        self,
        state: tuple[Any, ...],
        joint_action: tuple[Any, ...],
        rng: np.random.Generator | None = None,
    ) -> tuple[tuple[Any, ...], list[float], bool]:
        """Execute joint_action and return (next_state, per_entity_rewards, done)."""
        raise NotImplementedError

    def step(
        self,
        state: tuple[Any, ...],
        action: Any,
        rng: np.random.Generator | None = None,
    ) -> tuple[tuple[Any, ...], float, bool]:
        """Standard MDP step supporting either joint tuple action or single-entity (k, a_k)."""
        if (
            isinstance(action, tuple)
            and len(action) == 2
            and isinstance(action[0], int)
            and len(state) != 2
        ):
            # Single-entity sequential move (k, a_k); all other entities take fallback
            k, a_k = action
            joint = tuple(
                a_k if i == k else self.fallback_action(i, state[i])
                for i in range(self.num_entities)
            )
            nxt, rews, done = self.step_entities(state, joint, rng=rng)
            return nxt, float(sum(rews)), done
        nxt, rews, done = self.step_entities(state, action, rng=rng)
        return nxt, float(sum(rews)), done


# ---------------------------------------------------------------------------
# Discrete Wide Market (Quasilinear Fisher Clearing + Online Local TD Bidding)
# ---------------------------------------------------------------------------


@dataclass
class CoaseanBundleTrader:
    """A Coasean firm/coordinator agent inside a Wide Market.

    Purchases a multi-entity Leontief bundle (multiple entity states simultaneously)
    when spot markets cannot coordinate non-convex complementarities (e.g. Stag Hunt).
    """

    agent_id: str
    entities: tuple[int, ...]
    applicable_fn: Any  # callable(state) -> bool
    joint_action_fn: Any  # callable(state) -> dict[int, action]
    initial_wealth: float = 50.0
    init_bid: float = 22.0
    lr: float = 0.35

    def __post_init__(self) -> None:
        self.q_table: dict[Any, float] = {}

    def bid(self, state: tuple[Any, ...]) -> float:
        if not self.applicable_fn(state):
            return -np.inf
        key = tuple(state[k] for k in self.entities)
        return self.q_table.get(key, self.init_bid)

    def update(self, state: tuple[Any, ...], target: float) -> None:
        key = tuple(state[k] for k in self.entities)
        old = self.q_table.get(key, self.init_bid)
        self.q_table[key] = (1.0 - self.lr) * old + self.lr * target


class DiscreteWideMarket:
    """Wide Market for general discrete Resource-Coupled Multi-Entity RL.

    At step t:
    - Active goods are the K currently occupied entity states (supply 1 each)
      plus R shared renewable resource capacities C_t (total K + R goods).
    - For each entity k and local action a_k, a purely local specialist trader
      maintains a local value table Q_{k, a_k}(u_k) (never observing other entities!)
      and submits a Leontief bid for bundle (e_k + d_k(u_k, a_k)).
    - QuasilinearFisherClearing solves for exact equilibrium allocations y* and
      prices (p_ent[0..K-1], p_res[0..R-1]).
    - Resource prices p_res act as exact Lagrangian decomposition multipliers:
      p_ent[k] = max_{a_k} (Q_{k, a_k}(u_k) - p_res . d_k(u_k, a_k)).
    - Previous owners receive discounted resale gamma * p_ent[k] and update their
      local Q_{k, a_k}(u_k) purely from realized (r_{k, t-1} + gamma * p_ent[k]).
    """

    def __init__(
        self,
        env: ResourceCoupledMDP,
        init_bid: float = 12.0,
        lr: float = 0.35,
        initial_wealth: float = 500.0,
        epsilon: float = 0.05,
        epsilon_decay: float = 0.99,
        min_epsilon: float = 0.0,
        coasean_traders: Sequence[CoaseanBundleTrader] = (),
        enforce_hard_budget: bool = False,
        risk_fraction: float = 1.0,
    ):
        self.env = env
        self.gamma = env.gamma
        self.init_bid = float(init_bid)
        self.lr = float(lr)
        self.initial_wealth = float(initial_wealth)
        self.epsilon = float(epsilon)
        self.epsilon_decay = float(epsilon_decay)
        self.min_epsilon = float(min_epsilon)
        self.enforce_hard_budget = bool(enforce_hard_budget)
        self.risk_fraction = float(risk_fraction)
        self.clearing = QuasilinearFisherClearing(tol=1e-8)

        # Local bid tables: q_tables[k][(u_k, a_k)] -> estimated gross value
        self.q_tables: list[dict[tuple[Any, Any], float]] = [
            {} for _ in range(env.num_entities)
        ]
        # Wealth per specialist (k, a_k) — initialized dynamically as actions appear
        self.wealths: dict[tuple[int, Any], float] = {}
        self.coasean_traders: list[CoaseanBundleTrader] = list(coasean_traders)
        self.coasean_wealths: dict[str, float] = {
            ct.agent_id: float(ct.initial_wealth) for ct in self.coasean_traders
        }
        self.last_resource_prices: np.ndarray = np.zeros(env.num_resources, dtype=float)

    def _get_q(self, k: int, u_k: Any, a_k: Any) -> float:
        return self.q_tables[k].get((u_k, a_k), self.init_bid)

    def _update_q(self, k: int, u_k: Any, a_k: Any, target: float) -> None:
        old = self._get_q(k, u_k, a_k)
        self.q_tables[k][(u_k, a_k)] = (1.0 - self.lr) * old + self.lr * target

    def _get_wealth(self, k: int, a_k: Any) -> float:
        key = (k, a_k)
        if key not in self.wealths:
            self.wealths[key] = self.initial_wealth
        return self.wealths[key]

    def run_episode(
        self,
        horizon: int,
        rng: np.random.Generator | None = None,
        train: bool = True,
    ) -> dict[str, Any]:
        if rng is None:
            rng = np.random.default_rng()

        K = self.env.num_entities
        R = self.env.num_resources
        state = self.env.reset(rng)

        # Track previous step's owners for resale settlement
        prev_owners: list[tuple[str, Any, Any, float] | None] = [None] * K
        # Each entry: ("local", (u_prev, a_prev), None, r_prev) or ("coasean", ct, state_prev, r_sum_prev)
        prev_coasean_owner: tuple[CoaseanBundleTrader, tuple[Any, ...], float] | None = None

        ep_rewards: list[float] = []
        ep_res_prices: list[np.ndarray] = []

        eps_cur = self.epsilon if train else 0.0

        for t in range(horizon):
            caps = self.env.resource_capacities(state)
            # Active goods vector: 0..K-1 are entity-k current state goods (supply 1.0),
            # K..K+R-1 are shared resources (supply caps[0..R-1]).
            supply = np.concatenate([np.ones(K, dtype=float), caps])
            d_act = K + R

            bids: list[AgentBid] = []
            bid_meta: dict[str, tuple[str, Any]] = {}

            # Local specialist bids
            local_acts_by_k: list[list[Any]] = []
            for k in range(K):
                acts_k = self.env.local_actions(k, state[k])
                local_acts_by_k.append(acts_k)
                for a_idx, a_k in enumerate(acts_k):
                    aid = f"L_{k}_{a_idx}"
                    inp = np.zeros((1, d_act), dtype=float)
                    inp[0, k] = 1.0
                    dem = self.env.resource_demand(k, state[k], a_k)
                    if R > 0:
                        inp[0, K:] = dem
                    q_val = max(0.0, self._get_q(k, state[k], a_k))
                    w_val = self._get_wealth(k, a_k)
                    b_val = (self.risk_fraction * w_val) if self.enforce_hard_budget else w_val
                    bids.append(
                        AgentBid(aid, budget=b_val, inputs=inp, values=np.array([q_val]))
                    )
                    bid_meta[aid] = ("local", (k, a_k, dem))

            # Optional Coasean bundle trader bids
            for ct in self.coasean_traders:
                b_val = ct.bid(state)
                if b_val > -np.inf:
                    inp = np.zeros((1, d_act), dtype=float)
                    act_map = ct.joint_action_fn(state)
                    for k_ent in ct.entities:
                        inp[0, k_ent] = 1.0
                        if R > 0:
                            inp[0, K:] += self.env.resource_demand(
                                k_ent, state[k_ent], act_map[k_ent]
                            )
                    bids.append(
                        AgentBid(
                            ct.agent_id,
                            budget=self.coasean_wealths[ct.agent_id],
                            inputs=inp,
                            values=np.array([max(0.0, b_val)]),
                        )
                    )
                    bid_meta[ct.agent_id] = ("coasean", (ct, act_map))

            # Clear the K+R active goods via exact Quasilinear Fisher clearing
            res = self.clearing.clear(supply, bids)
            p_ent = res.prices[:K]
            p_res = res.prices[K:] if R > 0 else np.zeros(0, dtype=float)
            self.last_resource_prices = p_res.copy()
            ep_res_prices.append(p_res.copy())

            # Settle previous step's resale revenue & online TD updates
            if train:
                if prev_coasean_owner is not None:
                    ct_prev, st_prev, r_sum_prev = prev_coasean_owner
                    resale_bundle = self.gamma * float(
                        sum(p_ent[k_e] for k_e in ct_prev.entities)
                    )
                    self.coasean_wealths[ct_prev.agent_id] += resale_bundle
                    ct_prev.update(st_prev, r_sum_prev + resale_bundle)
                    prev_coasean_owner = None

                for k in range(K):
                    po = prev_owners[k]
                    if po is not None:
                        _, (u_prev, a_prev), _, r_prev = po
                        resale = self.gamma * float(p_ent[k])
                        self.wealths[(k, a_prev)] = (
                            self._get_wealth(k, a_prev) + resale
                        )
                        self._update_q(k, u_prev, a_prev, r_prev + resale)
                        prev_owners[k] = None

            # Select feasible discrete joint action from equilibrium allocations y*
            chosen_actions: list[Any] = [None] * K
            claimed_entities: set[int] = set()
            rem_caps = caps.copy()
            active_coasean: CoaseanBundleTrader | None = None

            # Check if a Coasean trader won its bundle (with probability = its batch scale,
            # or via fair epsilon-exploration when training so init_bid=0 works identically)
            for ct in self.coasean_traders:
                if ct.agent_id in res.activity_scales:
                    scale_c = float(res.activity_scales[ct.agent_id][0])
                    explore_c = train and eps_cur > 0.0 and float(rng.random()) < eps_cur
                    if scale_c > 1e-6 or explore_c:
                        if not train:
                            win_c = scale_c >= 0.5
                        else:
                            win_c = explore_c or (float(rng.random()) < min(1.0, scale_c))
                        if win_c and all(k_e not in claimed_entities for k_e in ct.entities):
                            _, act_map = bid_meta[ct.agent_id][1]
                            tot_dem = np.zeros(R, dtype=float)
                            if R > 0:
                                for k_e in ct.entities:
                                    tot_dem += self.env.resource_demand(
                                        k_e, state[k_e], act_map[k_e]
                                    )
                            if R == 0 or np.all(tot_dem <= rem_caps + 1e-9):
                                for k_e in ct.entities:
                                    chosen_actions[k_e] = act_map[k_e]
                                    claimed_entities.add(k_e)
                                rem_caps -= tot_dem
                                active_coasean = ct
                                # Deduct payment
                                if train:
                                    cost_c = float(
                                        sum(p_ent[k_e] for k_e in ct.entities)
                                        + (np.dot(p_res, tot_dem) if R > 0 else 0.0)
                                    )
                                    self.coasean_wealths[ct.agent_id] = max(
                                        1.0, self.coasean_wealths[ct.agent_id] - cost_c
                                    )
                                break

            # Remaining entities select actions according to equilibrium weights y*_{k, a_k}
            # Process entities in descending order of their max allocation weight (ties random)
            unclaimed = [k for k in range(K) if k not in claimed_entities]
            if len(unclaimed) > 1:
                order_scores = []
                for k in unclaimed:
                    max_y = 0.0
                    for a_idx in range(len(local_acts_by_k[k])):
                        aid = f"L_{k}_{a_idx}"
                        max_y = max(max_y, float(res.activity_scales[aid][0]))
                    order_scores.append((max_y, float(rng.random()), k))
                order_scores.sort(reverse=True)
                unclaimed = [x[2] for x in order_scores]

            for k in unclaimed:
                acts_k = local_acts_by_k[k]
                if train and eps_cur > 0.0 and float(rng.random()) < eps_cur:
                    # Explore uniformly among resource-feasible local actions
                    feas = [
                        a_k
                        for a_k in acts_k
                        if R == 0
                        or np.all(
                            self.env.resource_demand(k, state[k], a_k)
                            <= rem_caps + 1e-9
                        )
                    ]
                    a_sel = feas[int(rng.integers(len(feas)))] if feas else self.env.fallback_action(k, state[k])
                else:
                    weights = []
                    feas_acts = []
                    for a_idx, a_k in enumerate(acts_k):
                        dem = self.env.resource_demand(k, state[k], a_k)
                        if R == 0 or np.all(dem <= rem_caps + 1e-9):
                            aid = f"L_{k}_{a_idx}"
                            w_y = max(0.0, float(res.activity_scales[aid][0]))
                            weights.append(w_y)
                            feas_acts.append(a_k)
                    if not feas_acts:
                        a_sel = self.env.fallback_action(k, state[k])
                    else:
                        w_arr = np.array(weights, dtype=float)
                        if not train:
                            # Greedy evaluation on max equilibrium allocation (break ties by net Q)
                            max_w = float(np.max(w_arr))
                            if max_w > 1e-9:
                                best_idxs = np.where(w_arr >= max_w - 1e-9)[0]
                                a_sel = feas_acts[int(best_idxs[0])]
                            else:
                                # Pick highest net value Q - p_res . dem
                                net_vals = [
                                    self._get_q(k, state[k], a_k)
                                    - (float(np.dot(p_res, self.env.resource_demand(k, state[k], a_k))) if R > 0 else 0.0)
                                    for a_k in feas_acts
                                ]
                                a_sel = feas_acts[int(np.argmax(net_vals))]
                        else:
                            s_w = float(np.sum(w_arr))
                            if s_w > 1e-12:
                                probs = w_arr / s_w
                                a_sel = feas_acts[int(rng.choice(len(feas_acts), p=probs))]
                            else:
                                net_vals = [
                                    self._get_q(k, state[k], a_k)
                                    - (float(np.dot(p_res, self.env.resource_demand(k, state[k], a_k))) if R > 0 else 0.0)
                                    for a_k in feas_acts
                                ]
                                a_sel = feas_acts[int(np.argmax(net_vals))]

                chosen_actions[k] = a_sel
                if R > 0:
                    dem_sel = self.env.resource_demand(k, state[k], a_sel)
                    rem_caps = np.maximum(0.0, rem_caps - dem_sel)
                if train:
                    if self.enforce_hard_budget:
                        # Exact Fisher lottery-ticket settlement: every local specialist pays
                        # its exact Fisher expenditure p . q_a <= risk_fraction * w_a (never negative,
                        # zero artificial wealth floor, exact unbiased expected profit!).
                        for a_idx, a_k in enumerate(acts_k):
                            aid = f"L_{k}_{a_idx}"
                            spend_a = float(np.dot(res.prices, res.allocations[aid]))
                            if spend_a > 0.0:
                                self.wealths[(k, a_k)] = max(
                                    0.0, self._get_wealth(k, a_k) - spend_a
                                )
                    else:
                        dem_sel = self.env.resource_demand(k, state[k], a_sel)
                        cost_k = float(p_ent[k]) + (
                            float(np.dot(p_res, dem_sel)) if R > 0 else 0.0
                        )
                        self.wealths[(k, a_sel)] = max(
                            1.0, self._get_wealth(k, a_sel) - cost_k
                        )

            # Execute discrete joint action in the RL environment
            next_state, per_ent_rewards, done = self.env.step_entities(
                state, tuple(chosen_actions), rng=rng
            )
            ep_rewards.append(float(sum(per_ent_rewards)))

            # Credit immediate rewards and record owners for next step's resale
            if train:
                if active_coasean is not None:
                    r_sum = float(sum(per_ent_rewards[k_e] for k_e in active_coasean.entities))
                    self.coasean_wealths[active_coasean.agent_id] += r_sum
                    prev_coasean_owner = (active_coasean, state, r_sum)
                for k in unclaimed:
                    a_sel = chosen_actions[k]
                    r_k = float(per_ent_rewards[k])
                    self.wealths[(k, a_sel)] = self._get_wealth(k, a_sel) + r_k
                    prev_owners[k] = ("local", (state[k], a_sel), None, r_k)

            state = next_state
            if done:
                # Terminal step: resale price is 0
                if train:
                    if prev_coasean_owner is not None:
                        ct_prev, st_prev, r_sum_prev = prev_coasean_owner
                        ct_prev.update(st_prev, r_sum_prev)
                        prev_coasean_owner = None
                    for k in range(K):
                        po = prev_owners[k]
                        if po is not None:
                            _, (u_prev, a_prev), _, r_prev = po
                            self._update_q(k, u_prev, a_prev, r_prev)
                            prev_owners[k] = None
                break
        else:
            # Horizon ended: terminal resale = 0 (or bootstrap with terminal prices if episodic)
            if train:
                if prev_coasean_owner is not None:
                    ct_prev, st_prev, r_sum_prev = prev_coasean_owner
                    ct_prev.update(st_prev, r_sum_prev)
                for k in range(K):
                    po = prev_owners[k]
                    if po is not None:
                        _, (u_prev, a_prev), _, r_prev = po
                        self._update_q(k, u_prev, a_prev, r_prev)

        if train:
            self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)

        disc_ret = float(sum((self.gamma**t) * r for t, r in enumerate(ep_rewards)))
        return {
            "rewards": ep_rewards,
            "total_reward": float(sum(ep_rewards)),
            "discounted_return": disc_ret,
            "resource_prices": ep_res_prices,
        }


# ---------------------------------------------------------------------------
# Benchmark 1: Multi-Robot Spatial Gridworld (Decoupled, with walls)
# ---------------------------------------------------------------------------


class MultiRobotGridworldMDP(ResourceCoupledMDP):
    """K robots navigating a 4x4 gridworld with walls to reach their goals.

    Pure spatial RL task (zero economic framing):
    - State per robot k: (r, c, done_flag) on a 4x4 grid with interior walls.
    - Actions per robot: 0=Up, 1=Down, 2=Left, 3=Right, 4=Stay.
    - Sparse reward: +10.0 upon first reaching robot k's goal, 0 elsewhere.
    """

    DIRS = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1), 4: (0, 0)}

    def __init__(self, num_robots: int = 3, grid_size: int = 4, gamma: float = 0.9):
        super().__init__(num_entities=num_robots, num_resources=0, gamma=gamma)
        self.grid_size = grid_size
        self.walls = {(1, 1), (2, 2)} if grid_size >= 4 else set()
        # Deterministic distinct start/goal pairs with shortest path length 4..6
        all_starts = [(0, 0), (0, 3), (3, 0), (3, 3)]
        all_goals = [(3, 3), (3, 0), (0, 3), (0, 0)]
        self.starts = [all_starts[k % len(all_starts)] for k in range(num_robots)]
        self.goals = [all_goals[k % len(all_goals)] for k in range(num_robots)]
        self.shortest_paths = [self._bfs_dist(s, g) for s, g in zip(self.starts, self.goals)]

    def _bfs_dist(self, start: tuple[int, int], goal: tuple[int, int]) -> int:
        from collections import deque

        q = deque([(start, 0)])
        seen = {start}
        while q:
            (r, c), d = q.popleft()
            if (r, c) == goal:
                return d
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = r + dr, c + dc
                if (
                    0 <= nr < self.grid_size
                    and 0 <= nc < self.grid_size
                    and (nr, nc) not in self.walls
                    and (nr, nc) not in seen
                ):
                    seen.add((nr, nc))
                    q.append(((nr, nc), d + 1))
        return 99

    def optimal_discounted_return(self) -> float:
        """Exact optimal discounted return when all K robots move in parallel."""
        return float(sum(10.0 * (self.gamma ** (d - 1)) for d in self.shortest_paths))

    def sequential_oracle_ceiling(self) -> float:
        """Exact optimal discounted return if only 1 robot can move per step."""
        # Best ordering: shortest path first to get +10 earliest
        dists = sorted(self.shortest_paths)
        cum = 0
        total = 0.0
        for d in dists:
            cum += d
            total += 10.0 * (self.gamma ** (cum - 1))
        return float(total)

    def reset(self, rng: np.random.Generator | None = None) -> tuple[Any, ...]:
        return tuple((r, c, 0) for (r, c) in self.starts)

    def local_actions(self, k: int, local_state: Any) -> list[int]:
        if local_state[2] == 1:
            return [4]  # Stay once goal reached
        return [0, 1, 2, 3, 4]

    def fallback_action(self, k: int, local_state: Any) -> int:
        return 4

    def step_entities(
        self,
        state: tuple[Any, ...],
        joint_action: tuple[int, ...],
        rng: np.random.Generator | None = None,
    ) -> tuple[tuple[Any, ...], list[float], bool]:
        nxt_list = []
        rews = []
        for k in range(self.num_entities):
            r, c, done_k = state[k]
            if done_k == 1:
                nxt_list.append((r, c, 1))
                rews.append(0.0)
                continue
            dr, dc = self.DIRS[int(joint_action[k])]
            nr, nc = r + dr, c + dc
            if (
                0 <= nr < self.grid_size
                and 0 <= nc < self.grid_size
                and (nr, nc) not in self.walls
            ):
                r, c = nr, nc
            if (r, c) == self.goals[k]:
                nxt_list.append((r, c, 1))
                rews.append(10.0)
            else:
                nxt_list.append((r, c, 0))
                rews.append(0.0)
        all_done = all(u[2] == 1 for u in nxt_list)
        return tuple(nxt_list), rews, all_done


# ---------------------------------------------------------------------------
# Benchmark 2: Contested-Dock Multi-Robot Assignment & Navigation Gridworld
# ---------------------------------------------------------------------------


class ContestedDockGridworldMDP(ResourceCoupledMDP):
    """K=3 robots navigating a 3x3 warehouse to 3 unit-capacity delivery docks.

    All 3 robots start at the central hub (1, 0). The 3 delivery docks sit at
    (0, 1), (1, 2), and (2, 1) — each at exact Manhattan distance 2 from (1, 0)!
    With a 3-step episode deadline (H=3), every robot must navigate 2 steps to a
    dock and execute Deliver (action 4) at t=2.

    Robots have heterogeneous delivery values at each dock, and ALL 3 robots
    individually prefer Dock 0 (highest payoff) — creating severe contention:
        Robot 0: [15.0,  6.0,  4.0]  -> should take Dock 0 (margin +9)
        Robot 1: [11.0, 10.0,  5.0]  -> prefers Dock 0 (11 > 10), should take Dock 1
        Robot 2: [10.0,  8.5,  8.0]  -> prefers Dock 0 (10 > 8.5 > 8), should take Dock 2

    Optimal assignment: R0->Dock 0 (15), R1->Dock 1 (10), R2->Dock 2 (8) = 33.0 * gamma^2.
    Uncoordinated learners (IQL) collide at Dock 0 (capacity 1), whereas Wide Market
    congestion prices route robots cleanly to Docks 0, 1, and 2.
    """

    DIRS = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}

    def __init__(self, gamma: float = 0.9):
        super().__init__(num_entities=3, num_resources=3, gamma=gamma)
        self.rows = 3
        self.cols = 3
        self.dock_cells = [(0, 1), (1, 2), (2, 1)]
        self.starts = [(1, 0), (1, 0), (1, 0)]
        self.dock_values = np.array(
            [
                [15.0, 6.0, 4.0],
                [11.0, 10.0, 5.0],
                [10.0, 8.5, 8.0],
            ],
            dtype=float,
        )

    def optimal_discounted_return(self) -> float:
        # All 3 docks are distance 2 from (1, 0), delivering at t=2: sum = 33 * gamma^2
        return float((self.gamma**2) * (15.0 + 10.0 + 8.0))

    def reset(self, rng: np.random.Generator | None = None) -> tuple[Any, ...]:
        return tuple((r, c, 0) for (r, c) in self.starts)

    def resource_capacities(self, state: tuple[Any, ...]) -> np.ndarray:
        return np.ones(3, dtype=float)

    def local_actions(self, k: int, local_state: Any) -> list[int]:
        r, c, done_k = local_state
        if done_k == 1:
            return [5]
        acts = [0, 1, 2, 3, 5]
        if (r, c) in self.dock_cells:
            acts.append(4)  # Deliver at current dock
        return acts

    def fallback_action(self, k: int, local_state: Any) -> int:
        return 5

    def resource_demand(self, k: int, local_state: Any, action: int) -> np.ndarray:
        dem = np.zeros(3, dtype=float)
        r, c, done_k = local_state
        if done_k == 0 and action == 4 and (r, c) in self.dock_cells:
            dock_idx = self.dock_cells.index((r, c))
            dem[dock_idx] = 1.0
        return dem

    def step_entities(
        self,
        state: tuple[Any, ...],
        joint_action: tuple[int, ...],
        rng: np.random.Generator | None = None,
    ) -> tuple[tuple[Any, ...], list[float], bool]:
        if rng is None:
            rng = np.random.default_rng()
        # Check dock delivery collisions (if uncoordinated agents both choose Deliver at same dock)
        dock_claimants: dict[int, list[int]] = {0: [], 1: [], 2: []}
        for k in range(3):
            r, c, done_k = state[k]
            if done_k == 0 and joint_action[k] == 4 and (r, c) in self.dock_cells:
                dock_claimants[self.dock_cells.index((r, c))].append(k)

        dock_winner: dict[int, int] = {}
        for d_idx, claimants in dock_claimants.items():
            if len(claimants) == 1:
                dock_winner[d_idx] = claimants[0]
            elif len(claimants) > 1:
                # Collision! Random tie-break, losers are blocked and get 0 reward
                dock_winner[d_idx] = int(claimants[int(rng.integers(len(claimants)))])

        nxt_list = []
        rews = []
        for k in range(3):
            r, c, done_k = state[k]
            if done_k == 1:
                nxt_list.append((r, c, 1))
                rews.append(0.0)
                continue
            a = int(joint_action[k])
            if a == 4 and (r, c) in self.dock_cells:
                d_idx = self.dock_cells.index((r, c))
                if dock_winner.get(d_idx) == k:
                    nxt_list.append((r, c, 1))
                    rews.append(float(self.dock_values[k, d_idx]))
                else:
                    # Blocked by collision! Stay undelivered, 0 reward
                    nxt_list.append((r, c, 0))
                    rews.append(0.0)
            elif a in self.DIRS:
                dr, dc = self.DIRS[a]
                nr = min(max(r + dr, 0), self.rows - 1)
                nc = min(max(c + dc, 0), self.cols - 1)
                nxt_list.append((nr, nc, 0))
                rews.append(0.0)
            else:
                nxt_list.append((r, c, 0))
                rews.append(0.0)

        all_done = all(u[2] == 1 for u in nxt_list)
        return tuple(nxt_list), rews, all_done


# ---------------------------------------------------------------------------
# Benchmark 3: Stochastic Multi-Server Queueing & Job Scheduling MDP
# ---------------------------------------------------------------------------


class MultiServerQueueMDP(ResourceCoupledMDP):
    """Stochastic K-queue, C-server scheduling & routing RL problem.

    Classic operations-research / cloud-scheduling MDP:
    - K=4 heterogeneous job queues (local state = queue length q_k in {0..Q_max}).
    - C=2 heterogeneous shared servers (capacity 1 each per step: Fast GPU & Standard CPU).
    - Each step, each queue k chooses action:
        0: Wait (no server used, reward 0)
        1: Assign 1 job to Server 0 (GPU) -> consumes 1 unit of Server 0
        2: Assign 1 job to Server 1 (CPU) -> consumes 1 unit of Server 1
    - Completion reward R[k, c] depends on (queue k, server c), e.g., ML jobs gain
      much more from GPU while web jobs do well on CPU.
    - Stochastic Bernoulli job arrivals p_arr[k] add +1 job (up to Q_max) each step!
    """

    def __init__(self, max_q: int = 3, gamma: float = 0.9):
        super().__init__(num_entities=4, num_resources=2, gamma=gamma)
        self.max_q = int(max_q)
        # Job-server completion reward matrix (4 queues x 2 servers)
        # Q0 (ML train): GPU=12, CPU=3
        # Q1 (ML infer): GPU=10, CPU=5
        # Q2 (Web API) : GPU=6,  CPU=8
        # Q3 (Batch)   : GPU=4,  CPU=4
        self.service_rewards = np.array(
            [
                [12.0, 3.0],
                [10.0, 5.0],
                [6.0, 8.0],
                [4.0, 4.0],
            ],
            dtype=float,
        )
        self.arrival_probs = np.array([0.65, 0.70, 0.75, 0.80], dtype=float)

    def reset(self, rng: np.random.Generator | None = None) -> tuple[int, ...]:
        return (2, 2, 2, 2)

    def resource_capacities(self, state: tuple[int, ...]) -> np.ndarray:
        return np.ones(2, dtype=float)

    def local_actions(self, k: int, local_state: int) -> list[int]:
        if local_state <= 0:
            return [0]  # Empty queue can only Wait
        return [0, 1, 2]  # 0=Wait, 1=GPU(res 0), 2=CPU(res 1)

    def fallback_action(self, k: int, local_state: int) -> int:
        return 0

    def resource_demand(self, k: int, local_state: int, action: int) -> np.ndarray:
        dem = np.zeros(2, dtype=float)
        if local_state > 0 and action in (1, 2):
            dem[action - 1] = 1.0
        return dem

    def step_entities(
        self,
        state: tuple[int, ...],
        joint_action: tuple[int, ...],
        rng: np.random.Generator | None = None,
    ) -> tuple[tuple[int, ...], list[float], bool]:
        if rng is None:
            rng = np.random.default_rng()

        # Resolve server contention if multiple queues request the same server
        claimants: dict[int, list[int]] = {0: [], 1: []}
        for k in range(self.num_entities):
            if state[k] > 0 and joint_action[k] in (1, 2):
                claimants[int(joint_action[k]) - 1].append(k)

        winners: dict[int, int] = {}
        for s_idx, cls in claimants.items():
            if len(cls) == 1:
                winners[s_idx] = cls[0]
            elif len(cls) > 1:
                winners[s_idx] = int(cls[int(rng.integers(len(cls)))])

        nxt_list = []
        rews = []
        for k in range(self.num_entities):
            q = int(state[k])
            a = int(joint_action[k])
            rew = 0.0
            if q > 0 and a in (1, 2) and winners.get(a - 1) == k:
                q -= 1
                rew = float(self.service_rewards[k, a - 1])
            # Stochastic arrival
            if float(rng.random()) < self.arrival_probs[k]:
                q = min(self.max_q, q + 1)
            nxt_list.append(q)
            rews.append(rew)

        return tuple(nxt_list), rews, False

    def myopic_optimal_action(self, state: tuple[int, ...]) -> tuple[int, ...]:
        """Exact maximum-weight bipartite matching of non-empty queues to the 2 servers."""
        best_val = -1.0
        best_act = (0, 0, 0, 0)
        # Choose which queue gets server 0 (-1=none) and server 1 (-1=none)
        cands = [-1] + [k for k in range(4) if state[k] > 0]
        for k0 in cands:
            for k1 in cands:
                if k0 != -1 and k0 == k1:
                    continue
                v = (self.service_rewards[k0, 0] if k0 != -1 else 0.0) + (
                    self.service_rewards[k1, 1] if k1 != -1 else 0.0
                )
                if v > best_val:
                    best_val = v
                    act = [0, 0, 0, 0]
                    if k0 != -1:
                        act[k0] = 1
                    if k1 != -1:
                        act[k1] = 2
                    best_act = tuple(act)
        return best_act


# ---------------------------------------------------------------------------
# Benchmark 4: Multi-Stack Blocks World (Baum 1999 scaled to K parallel stacks)
# ---------------------------------------------------------------------------


class MultiStackBlocksWorldMDP(ResourceCoupledMDP):
    """K parallel mini Blocks World puzzles (generalizing Baum's 1999 Hayek benchmark).

    Each stack-workspace k has 2 blocks (colors 1, 2) on 2 pegs plus a gripper:
    - Initial state of workspace k: ((2, 1), (), 0) (blocks stacked inverted on peg 0)
    - Goal state: peg 0 == (1, 2), held == 0 -> reward +10.0 (shortest solution: 6 steps!)
      (grab 1 from peg0 -> drop on peg1 -> grab 2 from peg0 -> ... wait: to invert (2,1) -> (1,2)
       on 2 pegs: with 3 pegs or swap: grab 1->peg1, grab 2->peg2, grab 1->peg0, grab 2->peg0 = 8 steps;
       with 2 pegs + goal on peg 1: grab 1 -> drop peg1 -> grab 2 -> drop peg1 = 4 steps!)
    Let's use goal peg 1 == (1, 2): exact 4-step solution per stack!
    """

    def __init__(self, num_stacks: int = 3, gamma: float = 0.9):
        super().__init__(num_entities=num_stacks, num_resources=0, gamma=gamma)
        self.target_peg1 = (1, 2)

    def optimal_discounted_return(self) -> float:
        # Each workspace solves in 4 steps (t=0,1,2,3 -> reward at t=3): 10 * gamma^3 per stack
        return float(self.num_entities * 10.0 * (self.gamma**3))

    def sequential_oracle_ceiling(self) -> float:
        # 1 workspace moves per step -> finishes at steps 4, 8, 12, ...
        return float(
            sum(10.0 * (self.gamma ** (4 * (i + 1) - 1)) for i in range(self.num_entities))
        )

    def reset(self, rng: np.random.Generator | None = None) -> tuple[Any, ...]:
        # Each entity state: (peg0, peg1, held, done_flag)
        return tuple((((2, 1), (), 0, 0)) for _ in range(self.num_entities))

    def local_actions(self, k: int, local_state: Any) -> list[int]:
        peg0, peg1, held, done_k = local_state
        if done_k == 1:
            return [4]  # noop
        # 0: grab peg0, 1: grab peg1, 2: drop peg0, 3: drop peg1, 4: noop
        acts = []
        if held == 0:
            if len(peg0) > 0:
                acts.append(0)
            if len(peg1) > 0:
                acts.append(1)
        else:
            acts.extend([2, 3])
        acts.append(4)
        return acts

    def fallback_action(self, k: int, local_state: Any) -> int:
        return 4

    def step_entities(
        self,
        state: tuple[Any, ...],
        joint_action: tuple[int, ...],
        rng: np.random.Generator | None = None,
    ) -> tuple[tuple[Any, ...], list[float], bool]:
        nxt_list = []
        rews = []
        for k in range(self.num_entities):
            peg0, peg1, held, done_k = state[k]
            if done_k == 1:
                nxt_list.append((peg0, peg1, held, 1))
                rews.append(0.0)
                continue
            p0, p1 = list(peg0), list(peg1)
            a = int(joint_action[k])
            if a == 0 and held == 0 and len(p0) > 0:
                held = p0.pop()
            elif a == 1 and held == 0 and len(p1) > 0:
                held = p1.pop()
            elif a == 2 and held != 0:
                p0.append(held)
                held = 0
            elif a == 3 and held != 0:
                p1.append(held)
                held = 0
            t0, t1 = tuple(p0), tuple(p1)
            if t1 == self.target_peg1 and held == 0:
                nxt_list.append((t0, t1, 0, 1))
                rews.append(10.0)
            else:
                nxt_list.append((t0, t1, held, 0))
                rews.append(0.0)
        all_done = all(u[3] == 1 for u in nxt_list)
        return tuple(nxt_list), rews, all_done


# ---------------------------------------------------------------------------
# Benchmark 5: Stag-Hunt Coordination Gridworld (Failure Mode + Coasean Firm)
# ---------------------------------------------------------------------------


class StagHuntGridworldMDP(ResourceCoupledMDP):
    """2-robot non-convex coordination benchmark (Stag Hunt on a 5-cell corridor).

    Corridor positions: 0 (Hare_L), 1 (Start_0), 2 (Stag), 3 (Start_1), 4 (Hare_R).
    - Robot 0 starts at 1, Robot 1 starts at 3.
    - Actions: 0=Left, 1=Right, 2=Stay.
    - Non-convex payoff:
      * If BOTH robots reach cell 2 (Stag) on the same step: joint reward +20 (+10 each), done!
      * If only ONE robot visits cell 2 alone: Stag escapes, reward 0 (wasted step!).
      * If Robot 0 reaches cell 0 (Hare_L): safe reward +6 (done for R0).
      * If Robot 1 reaches cell 4 (Hare_R): safe reward +6 (done for R1).
    - Optimal joint return: 20.0 (both move toward cell 2 at t=0).
    - Safe uncoordinated Hare equilibrium: 6 + 6 = 12.0.
    - Because Stag capture has non-convex joint complementarity (supermodular, zero
      unilateral value!), a pure spot Wide Market without a joint bundle contract can
      settle at the safe Hare equilibrium (12.0) when optimistic exploration decays or
      when started near Hare; adding a Coasean firm trader that buys both robots'
      rights-to-act at (1, 3) and executes joint (Right, Left) immediately recovers 20.0!
    """

    def __init__(self, stag_reward: float = 20.0, hare_reward: float = 6.0, gamma: float = 0.9):
        super().__init__(num_entities=2, num_resources=0, gamma=gamma)
        self.stag_reward = float(stag_reward)
        self.hare_reward = float(hare_reward)

    def reset(self, rng: np.random.Generator | None = None) -> tuple[Any, ...]:
        # (pos, done_flag)
        return ((1, 0), (3, 0))

    def local_actions(self, k: int, local_state: Any) -> list[int]:
        if local_state[1] == 1:
            return [2]
        return [0, 1, 2]  # 0=Left, 1=Right, 2=Stay

    def fallback_action(self, k: int, local_state: Any) -> int:
        return 2

    def step_entities(
        self,
        state: tuple[Any, ...],
        joint_action: tuple[int, ...],
        rng: np.random.Generator | None = None,
    ) -> tuple[tuple[Any, ...], list[float], bool]:
        new_pos = []
        dones = []
        for k in range(2):
            pos, dk = state[k]
            if dk == 1:
                new_pos.append(pos)
                dones.append(1)
                continue
            a = int(joint_action[k])
            if a == 0:
                pos = max(0, pos - 1)
            elif a == 1:
                pos = min(4, pos + 1)
            new_pos.append(pos)
            dones.append(0)

        rews = [0.0, 0.0]
        # Simultaneous Stag capture at cell 2
        if dones[0] == 0 and dones[1] == 0 and new_pos[0] == 2 and new_pos[1] == 2:
            rews = [0.5 * self.stag_reward, 0.5 * self.stag_reward]
            return ((2, 1), (2, 1)), rews, True

        # Safe Hares at 0 (for R0) and 4 (for R1)
        if dones[0] == 0 and new_pos[0] == 0:
            rews[0] = self.hare_reward
            dones[0] = 1
        if dones[1] == 0 and new_pos[1] == 4:
            rews[1] = self.hare_reward
            dones[1] = 1

        nxt = ((new_pos[0], dones[0]), (new_pos[1], dones[1]))
        all_done = dones[0] == 1 and dones[1] == 1
        return nxt, rews, all_done

    def make_coasean_stag_trader(self, init_bid: float = 15.0) -> CoaseanBundleTrader:
        """Coasean firm that buys both robots at (1, 3) and coordinates Stag capture."""
        return CoaseanBundleTrader(
            agent_id="Coasean_Stag_Firm",
            entities=(0, 1),
            applicable_fn=lambda st: st[0] == (1, 0) and st[1] == (3, 0),
            joint_action_fn=lambda st: {0: 1, 1: 0},  # R0 Right -> 2, R1 Left -> 2
            initial_wealth=500.0,
            init_bid=init_bid,
            lr=0.4,
        )
