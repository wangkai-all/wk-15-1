"""
网络/个体仿真模块
Network / Agent-Based Simulation

在接触网络上模拟传染病的个体水平传播，可观察：
    - 空间传播模式
    - 随机性与随机性差异
    - 网络结构对传播的影响

支持的网络类型：
    - random:       Erdős–Rényi 随机图
    - small_world:  Watts-Strogatz 小世界网络
    - scale_free:   Barabási-Albert 无标度网络
    - grid:         二维网格 (von Neumann 邻域)
    - fully_connected: 完全连接图（对照用）

支持的模型：
    - SIR, SIRD, SEIR, SEIRS（与仓室模型对应）

扩展点：
    新增网络类型：实现 generate_xxx 函数，在 NETWORK_GENERATORS 注册
    新增个体模型：继承 AgentModelBase，实现 step() 方法，在 AGENT_MODELS 注册
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import networkx as nx
from collections import Counter


class AgentModelBase(ABC):
    """个体仿真模型基类"""

    name: str = "base"
    states: List[str] = []

    def __init__(self, graph: nx.Graph, params: Dict[str, Any] = None, seed: int = None):
        """
        Args:
            graph: 接触网络
            params: 模型参数字典
            seed: 随机种子
        """
        self.graph = graph
        self.n_agents = graph.number_of_nodes()
        self.params = self.default_params()
        if params:
            self.params.update(params)
        self.rng = np.random.default_rng(seed)
        self._states = None

    @classmethod
    def default_params(cls) -> Dict[str, Any]:
        return {}

    @abstractmethod
    def initialize(self, initial_infected: int = 1, **kwargs) -> np.ndarray:
        """
        初始化个体状态

        Args:
            initial_infected: 初始感染人数
            **kwargs: 其他初始条件

        Returns:
            状态数组 (shape: [n_agents])
        """
        pass

    @abstractmethod
    def step(self, states: np.ndarray, t: float, dt: float, beta_factor: float = 1.0) -> np.ndarray:
        """
        执行一步状态转移

        Args:
            states: 当前状态数组
            t: 当前时间
            dt: 时间步长
            beta_factor: 传染率调整因子（干预用）

        Returns:
            新的状态数组
        """
        pass

    def get_state_counts(self, states: np.ndarray) -> Dict[str, int]:
        """统计各状态人数"""
        counts = Counter(states)
        return {s: int(counts.get(s, 0)) for s in self.states}


class SIRAgentModel(AgentModelBase):
    """
    SIR 个体模型

    每个时间步：
    - 每个感染者以概率 β * dt 感染每个邻居
    - 每个感染者以概率 γ * dt 康复
    """

    name = "SIR"
    states = ["S", "I", "R"]

    @classmethod
    def default_params(cls) -> Dict[str, Any]:
        return {"beta": 0.3, "gamma": 0.1}

    def initialize(self, initial_infected: int = 1, **kwargs) -> np.ndarray:
        states = np.array(["S"] * self.n_agents, dtype="<U2")
        if initial_infected > 0:
            idx = self.rng.choice(self.n_agents, size=initial_infected, replace=False)
            states[idx] = "I"
        self._states = states
        return states

    def step(self, states: np.ndarray, t: float, dt: float, beta_factor: float = 1.0) -> np.ndarray:
        beta = self.params["beta"] * beta_factor
        gamma = self.params["gamma"]

        new_states = states.copy()
        is_infected = states == "I"
        is_susceptible = states == "S"

        # 感染过程：每个感染者尝试感染邻居
        for i in np.where(is_infected)[0]:
            neighbors = list(self.graph.neighbors(i))
            if not neighbors:
                continue
            # 每个邻居被感染的概率
            infect_prob = beta * dt
            infect_mask = self.rng.random(len(neighbors)) < infect_prob
            for j, infected in zip(neighbors, infect_mask):
                if infected and is_susceptible[j]:
                    new_states[j] = "I"
                    is_susceptible[j] = False

        # 康复过程
        recover_prob = gamma * dt
        infected_idx = np.where(new_states == "I")[0]
        recover_mask = self.rng.random(len(infected_idx)) < recover_prob
        for i in infected_idx[recover_mask]:
            new_states[i] = "R"

        return new_states


class SIRDAgentModel(SIRAgentModel):
    """SIRD 个体模型（含死亡）"""

    name = "SIRD"
    states = ["S", "I", "R", "D"]

    @classmethod
    def default_params(cls) -> Dict[str, Any]:
        return {"beta": 0.3, "gamma": 0.1, "mu": 0.01}

    def step(self, states: np.ndarray, t: float, dt: float, beta_factor: float = 1.0) -> np.ndarray:
        beta = self.params["beta"] * beta_factor
        gamma = self.params["gamma"]
        mu = self.params["mu"]

        new_states = states.copy()
        is_infected = states == "I"
        is_susceptible = states == "S"

        for i in np.where(is_infected)[0]:
            neighbors = list(self.graph.neighbors(i))
            if not neighbors:
                continue
            infect_prob = beta * dt
            infect_mask = self.rng.random(len(neighbors)) < infect_prob
            for j, infected in zip(neighbors, infect_mask):
                if infected and is_susceptible[j]:
                    new_states[j] = "I"
                    is_susceptible[j] = False

        recover_prob = gamma * dt
        die_prob = mu * dt
        infected_idx = np.where(new_states == "I")[0]

        for i in infected_idx:
            r = self.rng.random()
            if r < die_prob:
                new_states[i] = "D"
            elif r < die_prob + recover_prob:
                new_states[i] = "R"

        return new_states


class SEIRAgentModel(AgentModelBase):
    """SEIR 个体模型（含潜伏期）"""

    name = "SEIR"
    states = ["S", "E", "I", "R"]

    @classmethod
    def default_params(cls) -> Dict[str, Any]:
        return {"beta": 0.3, "sigma": 0.2, "gamma": 0.1}

    def initialize(self, initial_infected: int = 1, initial_exposed: int = 0, **kwargs) -> np.ndarray:
        states = np.array(["S"] * self.n_agents, dtype="<U2")
        if initial_infected > 0:
            idx = self.rng.choice(self.n_agents, size=initial_infected, replace=False)
            states[idx] = "I"
        if initial_exposed > 0:
            remaining = np.where(states == "S")[0]
            n_exp = min(initial_exposed, len(remaining))
            idx = self.rng.choice(remaining, size=n_exp, replace=False)
            states[idx] = "E"
        self._states = states
        return states

    def step(self, states: np.ndarray, t: float, dt: float, beta_factor: float = 1.0) -> np.ndarray:
        beta = self.params["beta"] * beta_factor
        sigma = self.params["sigma"]
        gamma = self.params["gamma"]

        new_states = states.copy()
        is_infected = states == "I"
        is_susceptible = states == "S"

        # 感染：I -> E
        for i in np.where(is_infected)[0]:
            neighbors = list(self.graph.neighbors(i))
            if not neighbors:
                continue
            infect_prob = beta * dt
            infect_mask = self.rng.random(len(neighbors)) < infect_prob
            for j, infected in zip(neighbors, infect_mask):
                if infected and is_susceptible[j]:
                    new_states[j] = "E"
                    is_susceptible[j] = False

        # 发病：E -> I
        onset_prob = sigma * dt
        exposed_idx = np.where(new_states == "E")[0]
        onset_mask = self.rng.random(len(exposed_idx)) < onset_prob
        for i in exposed_idx[onset_mask]:
            new_states[i] = "I"

        # 康复：I -> R
        recover_prob = gamma * dt
        infected_idx = np.where(new_states == "I")[0]
        recover_mask = self.rng.random(len(infected_idx)) < recover_prob
        for i in infected_idx[recover_mask]:
            new_states[i] = "R"

        return new_states


class SEIRSAgentModel(SEIRAgentModel):
    """SEIRS 个体模型（免疫力可丧失）"""

    name = "SEIRS"
    states = ["S", "E", "I", "R"]

    @classmethod
    def default_params(cls) -> Dict[str, Any]:
        return {"beta": 0.3, "sigma": 0.2, "gamma": 0.1, "omega": 0.01}

    def step(self, states: np.ndarray, t: float, dt: float, beta_factor: float = 1.0) -> np.ndarray:
        new_states = super().step(states, t, dt, beta_factor)

        omega = self.params["omega"]
        wane_prob = omega * dt
        recovered_idx = np.where(new_states == "R")[0]
        wane_mask = self.rng.random(len(recovered_idx)) < wane_prob
        for i in recovered_idx[wane_mask]:
            new_states[i] = "S"

        return new_states


AGENT_MODELS: Dict[str, type] = {
    "SIR": SIRAgentModel,
    "SIRD": SIRDAgentModel,
    "SEIR": SEIRAgentModel,
    "SEIRS": SEIRSAgentModel,
}


def generate_random_graph(n: int, p: float = 0.05, seed: int = None) -> nx.Graph:
    """生成 Erdős–Rényi 随机图"""
    return nx.erdos_renyi_graph(n, p, seed=seed)


def generate_small_world_graph(n: int, k: int = 4, p: float = 0.1, seed: int = None) -> nx.Graph:
    """生成 Watts-Strogatz 小世界网络"""
    return nx.watts_strogatz_graph(n, k, p, seed=seed)


def generate_scale_free_graph(n: int, m: int = 3, seed: int = None) -> nx.Graph:
    """生成 Barabási-Albert 无标度网络"""
    return nx.barabasi_albert_graph(n, m, seed=seed)


def generate_grid_graph(n_rows: int, n_cols: int = None) -> nx.Graph:
    """生成二维网格图 (von Neumann 邻域)"""
    if n_cols is None:
        n_cols = n_rows
    return nx.grid_2d_graph(n_rows, n_cols)


def generate_fully_connected_graph(n: int) -> nx.Graph:
    """生成完全连接图"""
    return nx.complete_graph(n)


NETWORK_GENERATORS: Dict[str, callable] = {
    "random": generate_random_graph,
    "small_world": generate_small_world_graph,
    "scale_free": generate_scale_free_graph,
    "grid": generate_grid_graph,
    "fully_connected": generate_fully_connected_graph,
}


def create_graph(
    graph_type: str,
    n: int = 100,
    seed: int = None,
    **kwargs
) -> nx.Graph:
    """
    工厂函数：创建网络

    Args:
        graph_type: 网络类型
        n: 节点数（网格图时为行数）
        seed: 随机种子
        **kwargs: 其他参数传递给生成函数

    Returns:
        NetworkX 图
    """
    gen = NETWORK_GENERATORS.get(graph_type.lower())
    if gen is None:
        raise ValueError(
            f"Unknown graph type: {graph_type}. "
            f"Available: {list(NETWORK_GENERATORS.keys())}"
        )

    if graph_type.lower() == "grid":
        n_cols = kwargs.pop("n_cols", n)
        return gen(n, n_cols)
    elif graph_type.lower() == "fully_connected":
        return gen(n)
    else:
        return gen(n, seed=seed, **kwargs)


class NetworkSimulator:
    """网络仿真器"""

    def __init__(
        self,
        model: AgentModelBase,
        intervention=None,
        record_snapshots: bool = False,
        snapshot_interval: int = 10,
    ):
        """
        Args:
            model: 个体模型
            intervention: 干预措施（可选）
            record_snapshots: 是否记录网络快照
            snapshot_interval: 快照记录间隔（步数）
        """
        self.model = model
        self.intervention = intervention
        self.record_snapshots = record_snapshots
        self.snapshot_interval = snapshot_interval

    def simulate(
        self,
        t_span: Tuple[float, float],
        dt: float = 0.1,
        initial_infected: int = 1,
        **kwargs
    ) -> Dict[str, Any]:
        """
        运行网络仿真

        Args:
            t_span: (t_start, t_end)
            dt: 时间步长
            initial_infected: 初始感染人数
            **kwargs: 传递给 model.initialize 的其他参数

        Returns:
            仿真结果字典
        """
        t0, tf = t_span
        n_steps = int(np.ceil((tf - t0) / dt)) + 1

        states = self.model.initialize(initial_infected=initial_infected, **kwargs)

        t_arr = np.zeros(n_steps)
        count_arr = []
        snapshots = []

        t_arr[0] = t0
        counts = self.model.get_state_counts(states)
        count_arr.append(counts)
        if self.record_snapshots:
            snapshots.append(states.copy())

        t = t0
        for step_idx in range(1, n_steps):
            t_next = t + dt

            beta_factor = 1.0
            if self.intervention is not None:
                beta_factor = self._intervention_effect(t_next)

            states = self.model.step(states, t, dt, beta_factor=beta_factor)

            t_arr[step_idx] = t_next
            counts = self.model.get_state_counts(states)
            count_arr.append(counts)

            if self.record_snapshots and step_idx % self.snapshot_interval == 0:
                snapshots.append(states.copy())

            t = t_next

            # 提前终止：没有感染且没有潜伏
            active = counts.get("I", 0) + counts.get("E", 0)
            if active == 0:
                t_arr = t_arr[: step_idx + 1]
                break

        # 整理结果
        states_list = self.model.states
        y_arr = np.zeros((len(t_arr), len(states_list)))
        for i, counts in enumerate(count_arr[: len(t_arr)]):
            for j, s in enumerate(states_list):
                y_arr[i, j] = counts.get(s, 0)

        result = {
            "t": t_arr,
            "y": y_arr,
            "compartments": states_list,
            "params": dict(self.model.params),
            "model": self.model.name,
            "simulation_type": "network",
            "graph_type": kwargs.get("graph_type", "unknown"),
            "n_agents": self.model.n_agents,
        }

        if self.record_snapshots:
            result["snapshots"] = snapshots
            result["snapshot_times"] = t_arr[:: self.snapshot_interval][: len(snapshots)]

        # 计算指标
        result["metrics"] = self._compute_metrics(result)

        return result

    def _intervention_effect(self, t: float) -> float:
        """计算干预对传染率的影响因子"""
        if self.intervention is None:
            return 1.0
        # 构造一个假的 params 来调用 apply
        fake_params = {"beta": 1.0}
        modified = self.intervention.apply(t, fake_params)
        return modified.get("beta", 1.0)

    def _compute_metrics(self, result: Dict[str, Any]) -> Dict[str, Any]:
        """计算关键指标"""
        t = result["t"]
        y = result["y"]
        comps = result["compartments"]
        idx = {name: i for i, name in enumerate(comps)}
        metrics = {}

        if "I" in idx:
            I = y[:, idx["I"]]
            peak_idx = np.argmax(I)
            metrics["peak_infected"] = float(I[peak_idx])
            metrics["peak_time"] = float(t[peak_idx])

        if "R" in idx:
            metrics["final_recovered"] = float(y[-1, idx["R"]])

        if "D" in idx:
            metrics["final_dead"] = float(y[-1, idx["D"]])

        total_infected = 0
        for s in ["I", "R", "D"]:
            if s in idx:
                total_infected += y[-1, idx[s]]
        metrics["total_ever_infected"] = float(total_infected)

        return metrics


def register_agent_model(name: str, model_cls: type) -> None:
    """注册新的个体模型（扩展点）"""
    AGENT_MODELS[name.upper()] = model_cls


def register_network_generator(name: str, gen_fn: callable) -> None:
    """注册新的网络生成器（扩展点）"""
    NETWORK_GENERATORS[name.lower()] = gen_fn
