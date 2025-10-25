from dataclasses import dataclass
from typing import Any, Collection
from uuid import UUID, uuid4


@dataclass
class POMDP:
    State: type | Collection
    Action: type | Collection
    Observation: type | Collection

    def transition(self, state, action):  # -> State
        pass  # return state

    def reward(self, state, action, state_new) -> float:
        pass

    def observe(self, state):  # -> Observation
        pass

    def run(self, agent: "Agent", state_zero, n_steps: int):
        state = state_zero
        history = []
        for t in range(n_steps):
            observation = self.observe(state)
            action = agent.policy(observation)
            state_new = self.transition(state, action)
            reward = self.reward(state, action, state_new)
            agent.reward(reward)
            history.append((state, action, reward, state_new))
            state = state_new
        return history


class MDP(POMDP):
    # Observation = State

    def observe(self, state):  # -> Observation
        return state

class Agent:
    def __init__(self, pomdp: POMDP):
        self.id = uuid4()
        self.pomdp = pomdp

    def policy(self, observation):  # -> Action
        pass

    def reward(self, reward: float):
        """Method for deciding what to do with received reward, if anything."""
        pass


class Trader(Agent):
    def __init__(self, pomdp: POMDP):
        super().__init__(pomdp)
        self.wealth = 0.0

    def bid(self, observation):
        """
        E.g.
        - float
        - D: observation -> float
        - D: (observation1 -> float) X (observation2 -> float) X ... (observationN -> float)
        Basically the "type" used by the mechanism.
        """
        pass

    def demand(self, prices: list[float]) -> list[float]:
        """
        For tatonnement mechanisms.
        Given prices, return demanded quantities.
        """
        pass

    def policy(self, observation):
        pass

    def reward(self, reward):
        self.wealth += reward


class EquilibriumComputer:
    """
    Computes market equilibrium allocations given bids from agents.

    A bid is any way an agent may express its preferences. Most generally it has the type:
    D: allocation -> float

    Single unit good (the entire state)
    - item: None
    - bid: float
    - allocation: dict[UUID, bool]  (who gets the good)
    - price: float

    Multiple unit goods:
    - item: list[str]
    - bid: dict[str, float]  (item -> value)
    - allocation: dict[UUID, list[str]]
    - price: dict[str, float]  (item -> price)

    Combinatorial goods:
    - item: vector of quantities (good1, good2, ..., goodN)
    - bid: vector -> float
    - allocation: dict[UUID, vector]
    - price: vector of prices

    Combinatorial goods but tatonnement (agent submits demand function):
    - inverse_bid: price vector -> quantity vector

    Combinatorial goods but additive:
    - bid: (good1 -> float) X (good2 -> float) X ... X (goodN -> float)

    """

    def compute(
        self, bids: dict[UUID, Any], wealths: dict[UUID, float], items: Any
    ) -> tuple[dict[UUID, Any], Any]:
        pass  # return allocations and prices


class SimpleSingleUnit(EquilibriumComputer):
    def compute(
        self, bids: dict[UUID, float], wealths: dict[UUID, float], item: None = None
    ) -> tuple[dict[UUID, bool], float]:
        bids_capped = {
            trader_id: min(bid, wealths[trader_id]) for trader_id, bid in bids.items()
        }
        winning_bidder_id = max(bids_capped, key=lambda id: bids_capped[id])
        winning_bid = bids_capped[winning_bidder_id]
        allocations = {
            trader_id: (trader_id == winning_bidder_id) for trader_id in bids
        }
        return allocations, winning_bid


class VickreySingleUnit(EquilibriumComputer):
    def compute(
        self, bids: dict[UUID, float], wealths: dict[UUID, float], item: None = None
    ) -> tuple[dict[UUID, bool], float]:
        bids_capped = {
            trader_id: min(bid, wealths[trader_id]) for trader_id, bid in bids.items()
        }
        sorted_bidders = sorted(
            bids_capped, key=lambda id: bids_capped[id], reverse=True
        )
        winning_bidder_id = sorted_bidders[0]
        second_highest_bid = (
            bids_capped[sorted_bidders[1]] if len(sorted_bidders) > 1 else 0.0
        )
        allocations = {
            trader_id: (trader_id == winning_bidder_id) for trader_id in bids
        }
        return allocations, second_highest_bid


# class CombinatorialVCGAuction(EquilibriumComputer):
#     def compute(
#         self,
#         bids: dict[UUID, callable[[list[float]], float]],
#         wealths: dict[UUID, float],
#         item: list[float],  # vector of goods available
#     ) -> tuple[dict[UUID, list[float]], list[float]]: ...


class TatonnementCombinatorial(EquilibriumComputer):
    def __init__(
        self,
        initial_prices: list[float] | None = None,
        max_iterations: int = 1000,
        price_adjustment_rate: float = 0.01,
        tol: float = 1e-3,
    ):
        self.initial_prices = initial_prices
        self.max_iterations = max_iterations
        self.price_adjustment_rate = price_adjustment_rate
        self.tol = tol

    def compute(
        self,
        demands: dict[UUID, callable[[list[float]], list[float]]],
        wealths: dict[UUID, float],
        item: list[float],  # vector of goods available
    ) -> tuple[dict[UUID, list[float]], list[float]]:
        # initialize prices
        prices = (
            self.initial_prices.copy()
            if self.initial_prices is not None
            else [1.0 for _ in item]
        )

        for iteration in range(self.max_iterations):
            # get demands at current prices
            demand_values: dict[UUID, list[float]] = {
                trader_id: demands[trader_id](prices) for trader_id in demands
            }
            # make sure demands do not exceed wealth
            for trader_id in demand_values:
                total_cost = sum(
                    p * q for p, q in zip(prices, demand_values[trader_id])
                )
                if total_cost > wealths[trader_id]:
                    scaling_factor = wealths[trader_id] / total_cost
                    demand_values[trader_id] = [
                        q * scaling_factor for q in demand_values[trader_id]
                    ]

            # update prices based on demand
            total_demand: list[float] = [
                sum(demand_values[trader_id][i] for trader_id in demand_values)
                for i in range(len(item))
            ]
            excess_demand: list[float] = [d - s for d, s in zip(total_demand, item)]
            if self._is_equilibrium(excess_demand):
                return demand_values, prices
            prices = self._update_prices(prices, excess_demand)

        # if we reach here, max iterations reached without convergence
        raise Exception(
            "Tatonnement did not converge within the maximum number of iterations."
        )

    def _is_equilibrium(self, excess_demand: list[float]) -> bool:
        return all(abs(ed) <= self.tol for ed in excess_demand)

    def _update_prices(
        self, prices: list[float], excess_demand: list[float]
    ) -> list[float]:
        new_prices = []
        for p, ed in zip(prices, excess_demand):
            adjustment = self.price_adjustment_rate * ed
            new_price = max(p + adjustment, 0.01)  # prevent negative or zero prices
            new_prices.append(new_price)
        return new_prices


class DeepMarket(Agent):
    def __init__(
        self,
        pomdp: POMDP,
        rent: float = 0.001,
        mechanism: EquilibriumComputer = VickreySingleUnit(),
    ):
        super().__init__(pomdp)
        self.subagents: dict[UUID, Trader] = {}
        # track the subagent wealths separately, so traders can be customized to even not know their wealth
        self.subagent_cashes: dict[UUID, float] = {}
        self.current_owner_id: UUID | None = None
        self._auction_history = []
        self.rent = rent
        self.mechanism = mechanism
        self.t = 0

    @property
    def current_owner(self) -> Trader | None:
        if self.current_owner_id is None:
            return None
        return self.subagents[self.current_owner_id]

    # enumerate agents and allocate wealth to them
    def agent_father(self, t: int):
        # create new agents; allocate wealth to them, perhaps taking from existing agents
        pass

    def auction(self, observation):
        # father new batch of agents
        self.agent_father(self.t)
        self.t += 1

        # get bids
        bids = {
            trader_id: trader.bid(observation)
            for trader_id, trader in self.subagents.items()
        }

        # compute allocations and price
        allocations, price = self.mechanism.compute(bids, self.subagent_cashes)
        winning_bidder_id = next(
            trader_id for trader_id, allocated in allocations.items() if allocated
        )

        # pay bid to previous owner
        if self.current_owner is not None:
            # if it is None, it goes into the aether
            self.subagent_cashes[self.current_owner_id] += price
            self.current_owner.reward(price)

        # charge price
        self.subagent_cashes[winning_bidder_id] -= price
        self.subagents[winning_bidder_id].reward(-price)

        # transfer ownership
        self.current_owner_id = winning_bidder_id

        # charge rent
        self.current_owner.reward(
            -self.rent * self.subagent_cashes[self.current_owner_id]
        )

        self._auction_history.append(
            {
                "bids": bids,
                "winning_bidder_id": winning_bidder_id,
                "price": price,
            }
        )

    def policy(self, observation):
        self.auction(observation)
        action = self.current_owner.policy(observation)
        return action

    def reward(self, reward: float):
        # allocate reward to current owner
        if self.current_owner is not None:
            self.subagent_cashes[self.current_owner_id] += reward
            self.current_owner.reward(reward)


class FactorPOMDP(POMDP):
    State: type = list[float]  # vector of goods
    Observation: type = list[float]  # vector of observed goods

    def exercised_right(
        self, observation: list[float], action, full_state, agent=None
    ) -> list[float]:  # -> State
        """given some observed goods, what are the "true" goods underlying which will be transformed
        by the agent's actions?
        
        make sure that observe(exercised_right(observation, ...))) == observation
        and action(exercised_right(observe(state)))) + (full_state - state) == action(full_state)
        """
        pass

    def run(self, agent: "WideMarket", state_zero, n_steps: int):
        state = state_zero
        history = []
        for t in range(n_steps):
            observation = self.observe(state)
            # actions = {trader_ID: {"observation": vector, "action": action}, ...}
            commands: dict[UUID, dict] = agent.policy(observation)

            assert sum(command["observation"] for command in commands.values()) <= observation
            assert sum(self.exercised_right(command["observation"], command["action"], state, agent) for command in commands.values()) <= state

            for trader_id, command in commands.items():
                exercised_substate = self.exercised_right(
                    observation=command["observation"], action=command["action"], full_state=state, agent=agent.subagents[trader_id]
                )
                command["exercised_state"] = exercised_substate
                substate_new = self.transition(exercised_substate, command["action"])
                reward = self.reward(exercised_substate, command["action"], substate_new)
                commands[trader_id]["reward"] = reward
                commands[trader_id]["state_new"] = substate_new
            
            # recombine state
            state_new = state + sum(
                command["state_new"] - command["exercised_state"] for command in commands.values()
            ) 
            rewards = {trader_id: command["reward"] for trader_id, command in commands.items()}
            agent.reward(rewards)
            history.append((state, commands, rewards, state_new))
            state = state_new
        return history

class FactorMDP(FactorPOMDP, MDP):
    def exercised_right(self, observation, action, full_state, agent=None):
        return observation

class WideMarket(Agent):
    # assumes that the state space is a vector space of "goods"

    def __init__(
        self,
        pomdp: POMDP,
        rent: float = 0.001,
        mechanism: EquilibriumComputer = TatonnementCombinatorial(),
    ):
        super().__init__(pomdp)
        self.subagents: dict[UUID, Trader] = {}
        self.subagent_cashes: dict[UUID, float] = {}
        self.subagent_properties: dict[UUID, list[float]] = {}
        self._auction_history = []
        self.rent = rent
        self.mechanism = mechanism
        self.t = 0

    def agent_father(self, t: int):
        # create new agents; allocate wealth and properties to them, perhaps taking from existing agents
        pass

    def auction(self, observation):
        # father new batch of agents
        self.agent_father(self.t)
        self.t += 1

        # get demands
        demands = {
            trader_id: trader.demand(observation)
            for trader_id, trader in self.subagents.items()
        }

        # compute allocations: dict[UUID, list[float]] and prices: list[float]
        allocations, prices = self.mechanism.compute(
            demands, self.subagent_cashes, item=observation
        )

        # compute wealth transfers
        for subagent_id in self.subagent_cashes:
            credit = sum(
                prices[i] * self.subagent_properties[subagent_id][i] for i in range(len(prices))
            )
            debit = sum(
                prices[i] * allocations[subagent_id][i] for i in range(len(prices))
            )
            self.subagent_cashes[subagent_id] += credit - debit
            self.subagents[subagent_id].reward(credit - debit)

            # charge rent
            self.subagents[subagent_id].reward(
                -self.rent * self.subagent_cashes[subagent_id]
            )
        
        # transfer ownerships
        self.subagent_properties = allocations

        self._auction_history.append(
            {
                "demands": demands,
                "allocations": allocations,
                "prices": prices,
            }
        )

    def policy(self, observation):
        self.auction(observation)
        commands = {}
        for trader_id, trader in self.subagents.items():
            commands[trader_id] = {
                "observation": self.subagent_properties[trader_id],
                "action": trader.policy(self.subagent_properties[trader_id]),
            }
        return commands
    
    def reward(self, rewards: dict[UUID, float]):
        # allocate rewards to current owners
        for trader_id, reward in rewards.items():
            self.subagent_cashes[trader_id] += reward
            self.subagents[trader_id].reward(reward)


        

