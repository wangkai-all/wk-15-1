"""
干预措施模块
Interventions

模拟公共卫生干预措施对传染病传播的影响。

支持的干预类型：
    - SocialDistancing: 社交距离，降低传染率 β
    - Quarantine:       隔离，降低传染率 + 减少感染者活动
    - Vaccination:      疫苗接种，将易感人群转移至免疫仓室
    - CombinedIntervention: 多种干预组合

每个干预有：
    - start_time:  生效开始时间
    - end_time:    生效结束时间
    - intensity:   强度 (0~1，0为无影响，1为最大强度)

扩展点：
    新增干预需继承 InterventionBase，实现：
        - is_active(t): 是否在当前时间生效
        - apply(t, params): 修改模型参数（参数型干预）
        - apply_state(t, y, model): 修改状态向量（状态型干预，可选）
    然后在 INTERVENTIONS 字典中注册即可
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Any, Optional, Tuple
import numpy as np


class InterventionBase(ABC):
    """干预措施基类"""

    name: str = "base"

    def __init__(
        self,
        start_time: float = 0.0,
        end_time: float = float("inf"),
        intensity: float = 1.0,
        **kwargs
    ):
        """
        Args:
            start_time: 干预开始时间
            end_time: 干预结束时间
            intensity: 干预强度 (0~1)
        """
        self.start_time = start_time
        self.end_time = end_time
        self.intensity = max(0.0, min(1.0, float(intensity)))

    def is_active(self, t: float) -> bool:
        """判断干预在时间 t 是否生效"""
        return self.start_time <= t <= self.end_time

    @abstractmethod
    def apply(self, t: float, params: Dict[str, Any]) -> Dict[str, Any]:
        """
        应用干预到模型参数

        Args:
            t: 当前时间
            params: 当前模型参数字典

        Returns:
            修改后的参数字典
        """
        pass

    def apply_state(
        self,
        t: float,
        y: np.ndarray,
        compartment_names: List[str]
    ) -> np.ndarray:
        """
        应用干预到状态向量（可选，用于疫苗等状态型干预）

        默认不修改状态。子类可覆盖。

        Args:
            t: 当前时间
            y: 当前状态向量
            compartment_names: 仓室名称列表

        Returns:
            修改后的状态向量
        """
        return y


class SocialDistancing(InterventionBase):
    """
    社交距离干预

    通过降低接触率来降低传染率 β。
    新 β = β_original * (1 - intensity * reduction_factor)

    参数:
        reduction_factor: 最大降低比例 (默认 0.8，即最多降低 80%)
        target_param: 目标参数名 (默认 "beta")
    """

    name = "social_distancing"

    def __init__(
        self,
        start_time: float = 0.0,
        end_time: float = float("inf"),
        intensity: float = 1.0,
        reduction_factor: float = 0.8,
        target_param: str = "beta",
        **kwargs
    ):
        super().__init__(start_time, end_time, intensity)
        self.reduction_factor = reduction_factor
        self.target_param = target_param

    def apply(self, t: float, params: Dict[str, Any]) -> Dict[str, Any]:
        params = dict(params)
        if not self.is_active(t):
            return params
        if self.target_param in params:
            factor = 1.0 - self.intensity * self.reduction_factor
            params[self.target_param] = params[self.target_param] * factor
        return params


class Quarantine(InterventionBase):
    """
    隔离干预

    隔离确诊患者，大幅降低其传播能力。
    同时可能降低整体接触率。

    模型简化为降低 β（类似社交距离但更强），
    也可配合降低 I 仓室的有效传播人数。

    参数:
        beta_reduction: β 的降低比例
        coverage: 隔离覆盖率 (多少比例的感染者被隔离)
    """

    name = "quarantine"

    def __init__(
        self,
        start_time: float = 0.0,
        end_time: float = float("inf"),
        intensity: float = 1.0,
        beta_reduction: float = 0.9,
        coverage: float = 0.7,
        **kwargs
    ):
        super().__init__(start_time, end_time, intensity)
        self.beta_reduction = beta_reduction
        self.coverage = coverage

    def apply(self, t: float, params: Dict[str, Any]) -> Dict[str, Any]:
        params = dict(params)
        if not self.is_active(t):
            return params
        if "beta" in params:
            effective_coverage = self.coverage * self.intensity
            # 被隔离的感染者不再传播，等效于 β 降低
            factor = 1.0 - effective_coverage * self.beta_reduction
            params["beta"] = params["beta"] * factor
        return params


class Vaccination(InterventionBase):
    """
    疫苗接种干预

    每天将一定比例的易感人群 (S) 转移到免疫/康复仓室 (R)。
    疫苗生效后获得免疫力（进入 R 仓室）。

    参数:
        daily_rate: 每日接种比例 (相对于总人口)
        efficacy: 疫苗有效率 (0~1)
        target_compartment: 目标仓室 (默认 "R"，也可以是 "V" 等)
    """

    name = "vaccination"

    def __init__(
        self,
        start_time: float = 0.0,
        end_time: float = float("inf"),
        intensity: float = 1.0,
        daily_rate: float = 0.01,
        efficacy: float = 0.9,
        target_compartment: str = "R",
        **kwargs
    ):
        super().__init__(start_time, end_time, intensity)
        self.daily_rate = daily_rate
        self.efficacy = efficacy
        self.target_compartment = target_compartment

    def apply(self, t: float, params: Dict[str, Any]) -> Dict[str, Any]:
        # 疫苗不修改参数，而是修改状态（见 apply_state）
        return params

    def apply_state(
        self,
        t: float,
        y: np.ndarray,
        compartment_names: List[str]
    ) -> np.ndarray:
        y = y.copy()
        if not self.is_active(t):
            return y

        # 找到 S 仓室和目标仓室的索引
        try:
            s_idx = compartment_names.index("S")
            target_idx = compartment_names.index(self.target_compartment)
        except ValueError:
            return y

        N = y.sum()
        if N <= 0:
            return y

        # 每日接种人数 = daily_rate * intensity * N 人
        # 但不能超过 S 仓室人数
        daily_vaccinated = self.daily_rate * self.intensity * N
        vaccinated = min(daily_vaccinated, y[s_idx])
        effectively_immunized = vaccinated * self.efficacy

        y[s_idx] -= vaccinated
        y[target_idx] += effectively_immunized
        # 无效接种的部分仍在 S（简化：疫苗无效者仍算接种了但不免疫）
        # 更精确的模型可以加 V 仓室，这里简化处理

        return y


class CombinedIntervention(InterventionBase):
    """
    组合干预：多种干预同时生效

    按顺序应用所有干预措施。
    """

    name = "combined"

    def __init__(self, interventions: List[InterventionBase], **kwargs):
        super().__init__(start_time=0, end_time=float("inf"), intensity=1.0)
        self.interventions = interventions

    def is_active(self, t: float) -> bool:
        return any(iv.is_active(t) for iv in self.interventions)

    def apply(self, t: float, params: Dict[str, Any]) -> Dict[str, Any]:
        for iv in self.interventions:
            params = iv.apply(t, params)
        return params

    def apply_state(
        self,
        t: float,
        y: np.ndarray,
        compartment_names: List[str]
    ) -> np.ndarray:
        for iv in self.interventions:
            y = iv.apply_state(t, y, compartment_names)
        return y


INTERVENTIONS: Dict[str, type] = {
    "social_distancing": SocialDistancing,
    "quarantine": Quarantine,
    "vaccination": Vaccination,
    "combined": CombinedIntervention,
}


def create_intervention(
    intervention_type: str,
    **kwargs
) -> InterventionBase:
    """
    工厂函数：创建干预实例

    Args:
        intervention_type: 干预类型
        **kwargs: 干预参数

    Returns:
        干预实例
    """
    iv_cls = INTERVENTIONS.get(intervention_type.lower())
    if iv_cls is None:
        raise ValueError(
            f"Unknown intervention: {intervention_type}. "
            f"Available: {list(INTERVENTIONS.keys())}"
        )
    return iv_cls(**kwargs)


def create_combined_intervention(intervention_list: List[Dict[str, Any]]) -> CombinedIntervention:
    """
    从配置列表创建组合干预

    Args:
        intervention_list: 干预配置列表，每项含 type + 参数

    Returns:
        组合干预实例
    """
    interventions = []
    for cfg in intervention_list:
        iv_type = cfg.pop("type")
        interventions.append(create_intervention(iv_type, **cfg))
    return CombinedIntervention(interventions)


def register_intervention(name: str, intervention_cls: type) -> None:
    """
    注册新的干预类型（扩展点）

    Args:
        name: 干预名称
        intervention_cls: 干预类（继承 InterventionBase）
    """
    INTERVENTIONS[name.lower()] = intervention_cls
