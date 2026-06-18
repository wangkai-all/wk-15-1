"""
仓室模型模块
Compartment Models

基于常微分方程 (ODE) 的仓室模型，描述各仓室人数随时间的变化。

支持的模型：
    - SIR:    易感(S) -> 感染(I) -> 康复(R)
    - SIRD:   SIR + 死亡(D) 仓室
    - SEIR:   易感(S) -> 潜伏(E) -> 感染(I) -> 康复(R)
    - SEIRS:  SEIR + 康复者失去免疫力回到易感 (R -> S)

基本再生数 R0 = β / γ  (SIR模型)
    β: 传染率 (每人每天感染人数)
    γ: 康复率 (1/感染期)

扩展点：
    新增仓室模型需继承 CompartmentModelBase，实现：
        - compartment_names: 仓室名称列表（顺序与状态向量一致）
        - ode(t, y, params): 右端函数
        - default_params(): 默认参数
    然后在 MODELS 字典中注册即可
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Tuple, Any, Optional
import numpy as np

from .integrators import integrate


class CompartmentModelBase(ABC):
    """仓室模型基类"""

    name: str = "base"
    compartment_names: List[str] = []

    def __init__(self, params: Dict[str, Any] = None, N: float = 1000.0):
        """
        Args:
            params: 模型参数字典
            N: 总人口数
        """
        self.params = self.default_params()
        if params:
            self.params.update(params)
        self.N = float(N)

    @classmethod
    def default_params(cls) -> Dict[str, Any]:
        """返回默认参数字典"""
        return {}

    @abstractmethod
    def ode(self, t: float, y: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
        """
        右端函数 dy/dt = f(t, y, params)

        Args:
            t: 时间
            y: 状态向量 (各仓室人数)
            params: 参数字典（可能因干预而动态变化）

        Returns:
            dy/dt 向量
        """
        pass

    def initial_state(self, I0: float = 1.0, **kwargs) -> np.ndarray:
        """
        构造初始状态向量

        Args:
            I0: 初始感染人数
            **kwargs: 其他仓室初始值

        Returns:
            初始状态向量
        """
        raise NotImplementedError

    def simulate(
        self,
        t_span: Tuple[float, float],
        dt: float = 0.1,
        method: str = "rk4",
        I0: float = 1.0,
        intervention=None,
        **kwargs
    ) -> Dict[str, Any]:
        """
        运行仿真

        Args:
            t_span: (t_start, t_end)
            dt: 时间步长
            method: 积分方法
            I0: 初始感染人数
            intervention: 干预对象（可选），用于动态修改 params
            **kwargs: 其他初始条件

        Returns:
            仿真结果字典
        """
        y0 = self.initial_state(I0=I0, **kwargs)

        def f(t, y, params):
            p = dict(params)
            if intervention is not None:
                p = intervention.apply(t, p)
            return self.ode(t, y, p)

        def step_callback(t, y):
            if intervention is not None:
                return intervention.apply_state(t, y, self.compartment_names)
            return y

        result = integrate(
            f=f,
            y0=y0,
            t_span=t_span,
            dt=dt,
            method=method,
            params=self.params,
            step_callback=step_callback if intervention else None,
        )

        result["compartments"] = self.compartment_names
        result["params"] = dict(self.params)
        result["N"] = self.N
        result["model"] = self.name

        metrics = self._compute_metrics(result)
        result["metrics"] = metrics

        return result

    def _compute_metrics(self, result: Dict[str, Any]) -> Dict[str, Any]:
        """
        计算关键指标：峰值、峰值时间、拐点、总感染规模等

        Args:
            result: 仿真结果

        Returns:
            指标字典
        """
        t = result["t"]
        y = result["y"]
        comps = self.compartment_names
        idx = {name: i for i, name in enumerate(comps)}
        metrics = {}

        if "I" in idx:
            I = y[:, idx["I"]]
            peak_idx = np.argmax(I)
            metrics["peak_infected"] = float(I[peak_idx])
            metrics["peak_time"] = float(t[peak_idx])
            metrics["final_infected"] = float(I[-1])

            dI = np.diff(I)
            if len(dI) > 0:
                max_incr_idx = np.argmax(dI)
                metrics["inflection_time"] = float(t[max_incr_idx + 1])
                metrics["max_growth_rate"] = float(dI[max_incr_idx])

        if "R" in idx:
            R = y[:, idx["R"]]
            metrics["final_recovered"] = float(R[-1])

        if "D" in idx:
            D = y[:, idx["D"]]
            metrics["final_dead"] = float(D[-1])
            if "R" in idx:
                metrics["total_ever_infected"] = float(R[-1] + D[-1] + (y[-1, idx["I"]] if "I" in idx else 0))
        elif "R" in idx and "I" in idx:
            metrics["total_ever_infected"] = float(R[-1] + y[-1, idx["I"]])

        if "beta" in self.params and "gamma" in self.params:
            metrics["R0"] = self.params["beta"] / self.params["gamma"]

        return metrics


class SIRModel(CompartmentModelBase):
    """
    SIR 模型

    dS/dt = -β * S * I / N
    dI/dt = β * S * I / N - γ * I
    dR/dt = γ * I

    参数:
        beta:  传染率 β
        gamma: 康复率 γ
    """

    name = "SIR"
    compartment_names = ["S", "I", "R"]

    @classmethod
    def default_params(cls) -> Dict[str, Any]:
        return {"beta": 0.3, "gamma": 0.1}

    def ode(self, t: float, y: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
        S, I, R = y
        beta = params["beta"]
        gamma = params["gamma"]
        N = S + I + R
        if N <= 0:
            return np.zeros(3)
        dS = -beta * S * I / N
        dI = beta * S * I / N - gamma * I
        dR = gamma * I
        return np.array([dS, dI, dR])

    def initial_state(self, I0: float = 1.0, R0: float = 0.0, **kwargs) -> np.ndarray:
        S0 = self.N - I0 - R0
        return np.array([S0, I0, R0])


class SIRDModel(CompartmentModelBase):
    """
    SIRD 模型 (SIR + 死亡仓室)

    dS/dt = -β * S * I / N
    dI/dt = β * S * I / N - γ * I - μ * I
    dR/dt = γ * I
    dD/dt = μ * I

    参数:
        beta:  传染率 β
        gamma: 康复率 γ
        mu:    死亡率 μ
    """

    name = "SIRD"
    compartment_names = ["S", "I", "R", "D"]

    @classmethod
    def default_params(cls) -> Dict[str, Any]:
        return {"beta": 0.3, "gamma": 0.1, "mu": 0.01}

    def ode(self, t: float, y: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
        S, I, R, D = y
        beta = params["beta"]
        gamma = params["gamma"]
        mu = params["mu"]
        N = S + I + R
        if N <= 0:
            return np.zeros(4)
        dS = -beta * S * I / N
        dI = beta * S * I / N - gamma * I - mu * I
        dR = gamma * I
        dD = mu * I
        return np.array([dS, dI, dR, dD])

    def initial_state(self, I0: float = 1.0, R0: float = 0.0, D0: float = 0.0, **kwargs) -> np.ndarray:
        S0 = self.N - I0 - R0 - D0
        return np.array([S0, I0, R0, D0])


class SEIRModel(CompartmentModelBase):
    """
    SEIR 模型 (含潜伏期)

    dS/dt = -β * S * I / N
    dE/dt = β * S * I / N - σ * E
    dI/dt = σ * E - γ * I
    dR/dt = γ * I

    参数:
        beta:  传染率 β
        sigma: 潜伏者发病速率 σ (1/潜伏期)
        gamma: 康复率 γ
    """

    name = "SEIR"
    compartment_names = ["S", "E", "I", "R"]

    @classmethod
    def default_params(cls) -> Dict[str, Any]:
        return {"beta": 0.3, "sigma": 0.2, "gamma": 0.1}

    def ode(self, t: float, y: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
        S, E, I, R = y
        beta = params["beta"]
        sigma = params["sigma"]
        gamma = params["gamma"]
        N = S + E + I + R
        if N <= 0:
            return np.zeros(4)
        dS = -beta * S * I / N
        dE = beta * S * I / N - sigma * E
        dI = sigma * E - gamma * I
        dR = gamma * I
        return np.array([dS, dE, dI, dR])

    def initial_state(self, I0: float = 1.0, E0: float = 0.0, R0: float = 0.0, **kwargs) -> np.ndarray:
        S0 = self.N - E0 - I0 - R0
        return np.array([S0, E0, I0, R0])


class SEIRSModel(CompartmentModelBase):
    """
    SEIRS 模型 (康复后可失去免疫力)

    dS/dt = -β * S * I / N + ω * R
    dE/dt = β * S * I / N - σ * E
    dI/dt = σ * E - γ * I
    dR/dt = γ * I - ω * R

    参数:
        beta:  传染率 β
        sigma: 潜伏者发病速率 σ
        gamma: 康复率 γ
        omega: 免疫力丧失速率 ω (1/免疫持续期)
    """

    name = "SEIRS"
    compartment_names = ["S", "E", "I", "R"]

    @classmethod
    def default_params(cls) -> Dict[str, Any]:
        return {"beta": 0.3, "sigma": 0.2, "gamma": 0.1, "omega": 0.01}

    def ode(self, t: float, y: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
        S, E, I, R = y
        beta = params["beta"]
        sigma = params["sigma"]
        gamma = params["gamma"]
        omega = params["omega"]
        N = S + E + I + R
        if N <= 0:
            return np.zeros(4)
        dS = -beta * S * I / N + omega * R
        dE = beta * S * I / N - sigma * E
        dI = sigma * E - gamma * I
        dR = gamma * I - omega * R
        return np.array([dS, dE, dI, dR])

    def initial_state(self, I0: float = 1.0, E0: float = 0.0, R0: float = 0.0, **kwargs) -> np.ndarray:
        S0 = self.N - E0 - I0 - R0
        return np.array([S0, E0, I0, R0])


MODELS: Dict[str, type] = {
    "SIR": SIRModel,
    "SIRD": SIRDModel,
    "SEIR": SEIRModel,
    "SEIRS": SEIRSModel,
}


def create_model(model_name: str, params: Dict[str, Any] = None, N: float = 1000.0) -> CompartmentModelBase:
    """
    工厂函数：根据名称创建模型实例

    Args:
        model_name: 模型名称 (SIR/SIRD/SEIR/SEIRS)
        params: 模型参数
        N: 总人口

    Returns:
        模型实例
    """
    model_cls = MODELS.get(model_name.upper())
    if model_cls is None:
        raise ValueError(
            f"Unknown model: {model_name}. "
            f"Available: {list(MODELS.keys())}"
        )
    return model_cls(params=params, N=N)


def register_model(name: str, model_cls: type) -> None:
    """
    注册新模型（扩展点）

    Args:
        name: 模型名称
        model_cls: 模型类（继承 CompartmentModelBase）
    """
    MODELS[name.upper()] = model_cls
