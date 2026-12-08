import numpy as np


def sphere(x):
    return float(np.sum(x ** 2))


def rosenbrock(x):
    return float(np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2))


def rastrigin(x):
    n = len(x)
    return float(10.0 * n + np.sum(x ** 2 - 10.0 * np.cos(2.0 * np.pi * x)))


def constrained_2d_obj(x):
    return float((x[0] - 3.0) ** 2 + (x[1] - 3.0) ** 2)


def constrained_2d_violation(x):
    g1 = x[0] + x[1] - 3.0
    g2 = x[0] ** 2 + x[1] ** 2 - 5.0
    return float(max(0.0, g1) + max(0.0, g2))


def no_constraint(_x):
    return 0.0


BENCHMARKS = {
    "Sphere (Đơn cực trị)": {
        "func": sphere,
        "constraint": no_constraint,
        "lb": np.array([-5.0, -5.0]),
        "ub": np.array([5.0, 5.0]),
        "optimum": np.array([0.0, 0.0]),
        "opt_val": 0.0,
        "constrained": False,
        "desc": "Địa hình dạng chảo trơn, 1 cực tiểu duy nhất tại (0, 0).",
    },
    "Rosenbrock (Thung lũng hẹp)": {
        "func": rosenbrock,
        "constraint": no_constraint,
        "lb": np.array([-2.5, -1.5]),
        "ub": np.array([2.5, 3.5]),
        "optimum": np.array([1.0, 1.0]),
        "opt_val": 0.0,
        "constrained": False,
        "desc": "Thung lũng cong hẹp (hàm kiểm thử số 1 trong bài báo CSO).",
    },
    "Rastrigin (Đa cực trị)": {
        "func": rastrigin,
        "constraint": no_constraint,
        "lb": np.array([-5.12, -5.12]),
        "ub": np.array([5.12, 5.12]),
        "optimum": np.array([0.0, 0.0]),
        "opt_val": 0.0,
        "constrained": False,
        "desc": "Rất nhiều hố cực trị địa phương, kiểm thử khả năng thoát bẫy.",
    },
    "Constrained 2D (Có ràng buộc)": {
        "func": constrained_2d_obj,
        "constraint": constrained_2d_violation,
        "lb": np.array([-2.0, -2.0]),
        "ub": np.array([5.0, 5.0]),
        "optimum": np.array([1.5, 1.5]),
        "opt_val": 4.5,
        "constrained": True,
        "desc": "Nghiệm tối ưu nằm ngay trên biên miền khả thi tại (1.5, 1.5).",
    },
}