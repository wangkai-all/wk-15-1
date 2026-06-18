"""
数值积分器模块
Numerical Integrators

提供常微分方程 (ODE) 的数值积分方法：
    - Euler 法 (一阶精度，简单直观，教学演示用)
    - RK4 法 (四阶龙格-库塔，精度更高，稳定性更好)

数值稳定性说明：
    - Euler 显式法：条件稳定。对于 dy/dt = λy，需 |λ*dt| ≤ 2
      对于 SIR 模型，典型 λ ≈ β，故 dt 应 ≤ 2/β
    - RK4：条件稳定，稳定域比 Euler 大得多，|λ*dt| ≤ 2.78
    - 本模块假设：所有状态变量非负（人数不能为负），
      在每步积分后进行裁剪 (clamp) 以保证数值稳定性

扩展点：
    新增积分器只需实现一个函数：
        def my_integrator(f, y0, t0, dt, **params):
            返回 (t_next, y_next)
    然后在 INTEGRATORS 字典中注册即可
"""

from typing import Callable, Tuple, Dict, Any
import numpy as np


def euler_step(
    f: Callable,
    y: np.ndarray,
    t: float,
    dt: float,
    params: Dict[str, Any] = None
) -> Tuple[float, np.ndarray]:
    """
    Euler 显式法单步积分

    y_{n+1} = y_n + dt * f(t_n, y_n)

    Args:
        f: 右端函数 f(t, y, params) -> dy/dt
        y: 当前状态向量
        t: 当前时间
        dt: 时间步长
        params: 模型参数字典

    Returns:
        (t_next, y_next): 下一时刻的时间和状态
    """
    params = params or {}
    dy = f(t, y, params)
    y_next = y + dt * dy
    y_next = np.maximum(y_next, 0.0)  # 人数不能为负
    return t + dt, y_next


def rk4_step(
    f: Callable,
    y: np.ndarray,
    t: float,
    dt: float,
    params: Dict[str, Any] = None
) -> Tuple[float, np.ndarray]:
    """
    四阶龙格-库塔 (RK4) 单步积分

    k1 = f(t_n, y_n)
    k2 = f(t_n + dt/2, y_n + dt/2 * k1)
    k3 = f(t_n + dt/2, y_n + dt/2 * k2)
    k4 = f(t_n + dt, y_n + dt * k3)
    y_{n+1} = y_n + dt/6 * (k1 + 2*k2 + 2*k3 + k4)

    Args:
        f: 右端函数 f(t, y, params) -> dy/dt
        y: 当前状态向量
        t: 当前时间
        dt: 时间步长
        params: 模型参数字典

    Returns:
        (t_next, y_next): 下一时刻的时间和状态
    """
    params = params or {}
    k1 = f(t, y, params)
    k2 = f(t + dt / 2, y + dt / 2 * k1, params)
    k3 = f(t + dt / 2, y + dt / 2 * k2, params)
    k4 = f(t + dt, y + dt * k3, params)
    y_next = y + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    y_next = np.maximum(y_next, 0.0)
    return t + dt, y_next


def integrate(
    f: Callable,
    y0: np.ndarray,
    t_span: Tuple[float, float],
    dt: float,
    method: str = "rk4",
    params: Dict[str, Any] = None,
    event_fn: Callable = None,
    event_value: float = None,
    step_callback: Callable = None,
) -> Dict[str, Any]:
    """
    对 ODE 系统进行完整积分

    Args:
        f: 右端函数 f(t, y, params) -> dy/dt
        y0: 初始状态向量
        t_span: (t_start, t_end) 时间区间
        dt: 时间步长
        method: 积分方法，"euler" 或 "rk4"
        params: 模型参数字典
        event_fn: 事件检测函数 event_fn(t, y) -> value，可选
        event_value: 触发事件的阈值（当 event_fn 穿过此值时停止），可选
        step_callback: 每步积分后的回调函数 callback(t, y) -> y，可选
                       用于状态型干预，返回修改后的状态

    Returns:
        dict with keys:
            - t: np.ndarray, 时间点序列
            - y: np.ndarray, 状态轨迹 (n_steps x n_vars)
            - n_steps: 积分步数
            - terminated_by_event: 是否因事件终止
    """
    integrator = INTEGRATORS.get(method.lower())
    if integrator is None:
        raise ValueError(
            f"Unknown integrator: {method}. "
            f"Available: {list(INTEGRATORS.keys())}"
        )

    params = params or {}
    t0, tf = t_span
    n_vars = len(y0)
    n_steps = int(np.ceil((tf - t0) / dt)) + 1

    t_arr = np.zeros(n_steps)
    y_arr = np.zeros((n_steps, n_vars))

    t_arr[0] = t0
    y_arr[0] = y0

    t = t0
    y = np.array(y0, dtype=float)
    terminated_by_event = False
    actual_steps = 1

    for i in range(1, n_steps):
        t_next, y_next = integrator(f, y, t, dt, params)

        if step_callback is not None:
            y_next = step_callback(t_next, y_next)
            y_next = np.maximum(y_next, 0.0)

        t_arr[i] = t_next
        y_arr[i] = y_next

        if event_fn is not None:
            val_prev = event_fn(t, y)
            val_curr = event_fn(t_next, y_next)
            if (val_prev - event_value) * (val_curr - event_value) <= 0:
                terminated_by_event = True
                actual_steps = i + 1
                break

        t = t_next
        y = y_next
        actual_steps = i + 1

    return {
        "t": t_arr[:actual_steps],
        "y": y_arr[:actual_steps],
        "n_steps": actual_steps,
        "terminated_by_event": terminated_by_event,
    }


INTEGRATORS: Dict[str, Callable] = {
    "euler": euler_step,
    "rk4": rk4_step,
}


def register_integrator(name: str, integrator_fn: Callable) -> None:
    """
    注册新的积分器（扩展点）

    Args:
        name: 积分器名称
        integrator_fn: 积分函数，签名同 euler_step
    """
    INTEGRATORS[name.lower()] = integrator_fn
