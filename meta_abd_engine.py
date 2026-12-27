from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, List, Optional, Sequence, Tuple
import numpy as np


@dataclass(frozen=True)
class Clause:
    metarule: str
    head_pred: str
    body_preds: Tuple[str, ...]
    clause_str: str


@dataclass(frozen=True)
class LogicProgram:
    name: str
    clauses: Tuple[Clause, ...]

    def prog_prob(self) -> float:
        n_literals = sum(len(c.body_preds) for c in self.clauses)
        distinct_preds = set()
        for c in self.clauses:
            distinct_preds.add(c.head_pred)
            distinct_preds.update(c.body_preds)
        m_preds = len(distinct_preds)
        denom = (n_literals + m_preds) * math.pi
        return 6.0 / (denom * denom)

    def pretty(self) -> str:
        return "\n".join(c.clause_str for c in self.clauses)

    def execute(self, digits: Sequence[int]) -> Optional[int]:
        if not digits:
            return None
        if self.name == "sum":
            acc = int(digits[0])
            for d in digits[1:]:
                acc += int(d)
            return acc
        if self.name == "product":
            acc = int(digits[0])
            for d in digits[1:]:
                acc *= int(d)
            return acc
        if self.name == "alt_prod_sum":
            acc = int(digits[0])
            for i, d in enumerate(digits[1:], start=1):
                if i % 2 == 1:
                    acc *= int(d)
                else:
                    acc += int(d)
            return acc
        if self.name == "alt_sum_prod":
            acc = int(digits[0])
            for i, d in enumerate(digits[1:], start=1):
                if i % 2 == 1:
                    acc += int(d)
                else:
                    acc *= int(d)
            return acc
        raise ValueError(f"Unknown program: {self.name}")


SUM_PROGRAM = LogicProgram(
    name="sum",
    clauses=(
        Clause("tailrec", "f", ("add", "f"), "f(A,B):-add(A,C),f(C,B)."),
        Clause("ident", "f", ("eq",), "f(A,B):-eq(A,B)."),
    ),
)

PRODUCT_PROGRAM = LogicProgram(
    name="product",
    clauses=(
        Clause("tailrec", "f", ("mult", "f"), "f(A,B):-mult(A,C),f(C,B)."),
        Clause("ident", "f", ("eq",), "f(A,B):-eq(A,B)."),
    ),
)

ALT_PROD_SUM_PROGRAM = LogicProgram(
    name="alt_prod_sum",
    clauses=(
        Clause("chain", "f", ("mult", "f_1"), "f(A,B):-mult(A,C),f_1(C,B)."),
        Clause("chain", "f_1", ("add", "f"), "f_1(A,B):-add(A,C),f(C,B)."),
        Clause("ident", "f", ("eq",), "f(A,B):-eq(A,B)."),
        Clause("ident", "f_1", ("eq",), "f_1(A,B):-eq(A,B)."),
    ),
)

ALT_SUM_PROD_PROGRAM = LogicProgram(
    name="alt_sum_prod",
    clauses=(
        Clause("chain", "f", ("add", "f_1"), "f(A,B):-add(A,C),f_1(C,B)."),
        Clause("chain", "f_1", ("mult", "f"), "f_1(A,B):-mult(A,C),f(C,B)."),
        Clause("ident", "f", ("eq",), "f(A,B):-eq(A,B)."),
        Clause("ident", "f_1", ("eq",), "f_1(A,B):-eq(A,B)."),
    ),
)


def solve_sum_exact(
    probs: np.ndarray,
    target: int,
    label_names: Sequence[int] = tuple(range(10)),
) -> Optional[Tuple[List[int], float]]:
    n = probs.shape[0]
    if n == 0 or target < 0:
        return None
    min_d = min(label_names)
    max_d = max(label_names)
    if target < n * min_d or target > n * max_d:
        return None

    eps = 1e-300
    log_p = np.log(np.clip(probs, eps, 1.0))

    dp_prev = {0: 0.0}
    back_ptrs: List[dict[int, Tuple[int, int]]] = []

    for i in range(n):
        rem_after = n - 1 - i
        lo_after = rem_after * min_d
        hi_after = rem_after * max_d
        dp_curr: dict[int, float] = {}
        back_curr: dict[int, Tuple[int, int]] = {}
        row = log_p[i]

        for s_prev, lp_prev in dp_prev.items():
            for l_idx, d in enumerate(label_names):
                s_new = s_prev + d
                if s_new + lo_after > target or s_new + hi_after < target:
                    continue
                cand = lp_prev + float(row[l_idx])
                best = dp_curr.get(s_new)
                if best is None or cand > best:
                    dp_curr[s_new] = cand
                    back_curr[s_new] = (s_prev, l_idx)

        if not dp_curr:
            return None
        dp_prev = dp_curr
        back_ptrs.append(back_curr)

    if target not in dp_prev:
        return None

    best_log_prob = dp_prev[target]
    labels_rev: List[int] = []
    cur_sum = target
    for i in range(n - 1, -1, -1):
        prev_sum, l_idx = back_ptrs[i][cur_sum]
        labels_rev.append(l_idx)
        cur_sum = prev_sum
    labels_rev.reverse()
    return labels_rev, float(math.exp(best_log_prob))


def _divisors(n: int) -> List[int]:
    if n <= 0:
        return []
    small, large = [], []
    i = 1
    while i * i <= n:
        if n % i == 0:
            small.append(i)
            if i != n // i:
                large.append(n // i)
        i += 1
    return small + large[::-1]


def solve_product_exact(
    probs: np.ndarray,
    target: int,
    label_names: Sequence[int] = tuple(range(10)),
) -> Optional[Tuple[List[int], float]]:
    n = probs.shape[0]
    if n == 0 or target < 0:
        return None

    eps = 1e-300
    log_p = np.log(np.clip(probs, eps, 1.0))

    if target == 0:
        try:
            zero_idx = list(label_names).index(0)
        except ValueError:
            return None
        best_each = np.argmax(log_p, axis=1).tolist()
        if zero_idx in best_each:
            lp = sum(float(log_p[i, best_each[i]]) for i in range(n))
            return best_each, float(math.exp(lp))

        best_i = min(
            range(n),
            key=lambda i: float(log_p[i, best_each[i]] - log_p[i, zero_idx]),
        )
        best_each[best_i] = zero_idx
        lp = sum(float(log_p[i, best_each[i]]) for i in range(n))
        return best_each, float(math.exp(lp))

    valid_digits = [
        (l_idx, d)
        for l_idx, d in enumerate(label_names)
        if d > 0 and target % d == 0
    ]
    if not valid_digits:
        return None

    dp_prev = {1: 0.0}
    back_ptrs: List[dict[int, Tuple[int, int]]] = []

    for i in range(n):
        dp_curr: dict[int, float] = {}
        back_curr: dict[int, Tuple[int, int]] = {}
        row = log_p[i]

        for p_prev, lp_prev in dp_prev.items():
            rem_target = target // p_prev
            for l_idx, d in valid_digits:
                if rem_target % d != 0:
                    continue
                p_new = p_prev * d
                cand = lp_prev + float(row[l_idx])
                best = dp_curr.get(p_new)
                if best is None or cand > best:
                    dp_curr[p_new] = cand
                    back_curr[p_new] = (p_prev, l_idx)

        if not dp_curr:
            return None
        dp_prev = dp_curr
        back_ptrs.append(back_curr)

    if target not in dp_prev:
        return None

    best_log_prob = dp_prev[target]
    labels_rev: List[int] = []
    cur_prod = target
    for i in range(n - 1, -1, -1):
        prev_prod, l_idx = back_ptrs[i][cur_prod]
        labels_rev.append(l_idx)
        cur_prod = prev_prod
    labels_rev.reverse()
    return labels_rev, float(math.exp(best_log_prob))


def solve_alt_op_exact(
    probs: np.ndarray,
    target: int,
    first_op: str,
    label_names: Sequence[int] = tuple(range(10)),
) -> Optional[Tuple[List[int], float]]:
    n = probs.shape[0]
    if n == 0 or target < 0:
        return None
    eps = 1e-300
    log_p = np.log(np.clip(probs, eps, 1.0))

    dp_prev: dict[int, float] = {}
    back_ptrs: List[dict[int, Tuple[Optional[int], int]]] = [{}]

    for l_idx, d in enumerate(label_names):
        if d <= target:
            cand = float(log_p[0, l_idx])
            if d not in dp_prev or cand > dp_prev[d]:
                dp_prev[d] = cand
                back_ptrs[0][d] = (None, l_idx)

    for i in range(1, n):
        op = first_op if (i % 2 == 1) else ("add" if first_op == "mult" else "mult")
        dp_curr: dict[int, float] = {}
        back_curr: dict[int, Tuple[Optional[int], int]] = {}
        row = log_p[i]

        for v_prev, lp_prev in dp_prev.items():
            for l_idx, d in enumerate(label_names):
                v_new = v_prev * d if op == "mult" else v_prev + d
                if v_new > target:
                    continue
                cand = lp_prev + float(row[l_idx])
                best = dp_curr.get(v_new)
                if best is None or cand > best:
                    dp_curr[v_new] = cand
                    back_curr[v_new] = (v_prev, l_idx)

        if not dp_curr:
            return None
        dp_prev = dp_curr
        back_ptrs.append(back_curr)

    if target not in dp_prev:
        return None

    best_log_prob = dp_prev[target]
    labels_rev: List[int] = []
    cur_v: Optional[int] = target
    for i in range(n - 1, -1, -1):
        prev_v, l_idx = back_ptrs[i][cur_v]
        labels_rev.append(l_idx)
        cur_v = prev_v
    labels_rev.reverse()
    return labels_rev, float(math.exp(best_log_prob))


@dataclass
class AbductionResult:
    program: LogicProgram
    labels_per_example: List[List[int]]
    labels_flat: List[int]
    abd_prob: float
    prog_prob: float
    total_score: float


def _solve_for_program(
    program: LogicProgram,
    probs: np.ndarray,
    target: int,
    label_names: Sequence[int],
) -> Optional[Tuple[List[int], float]]:
    if program.name == "sum":
        return solve_sum_exact(probs, target, label_names)
    if program.name == "product":
        return solve_product_exact(probs, target, label_names)
    if program.name == "alt_prod_sum":
        return solve_alt_op_exact(probs, target, "mult", label_names)
    if program.name == "alt_sum_prod":
        return solve_alt_op_exact(probs, target, "add", label_names)
    return None


class MetaAbdEngine:
    def __init__(
        self,
        candidate_programs: Optional[Sequence[LogicProgram]] = None,
        label_names: Sequence[int] = tuple(range(10)),
        max_clauses: int = 2,
    ):
        if candidate_programs is None:
            if max_clauses <= 2:
                candidate_programs = (SUM_PROGRAM, PRODUCT_PROGRAM)
            else:
                candidate_programs = (
                    SUM_PROGRAM,
                    PRODUCT_PROGRAM,
                    ALT_PROD_SUM_PROGRAM,
                    ALT_SUM_PROD_PROGRAM,
                )
        self.candidate_programs = tuple(candidate_programs)
        self.label_names = tuple(label_names)

    def abduce(
        self,
        batch_probs: Sequence[np.ndarray],
        batch_targets: Sequence[int],
    ) -> Optional[AbductionResult]:
        best_result: Optional[AbductionResult] = None
        best_log_score = -math.inf

        for prog in self.candidate_programs:
            p_prog = prog.prog_prob()
            log_p_prog = math.log(p_prog)

            labels_per_ex: List[List[int]] = []
            labels_flat: List[int] = []
            log_abd = 0.0
            feasible = True

            for probs, target in zip(batch_probs, batch_targets):
                sol = _solve_for_program(prog, probs, int(target), self.label_names)
                if sol is None:
                    feasible = False
                    break
                l_idxs, prob = sol
                if prob <= 0.0:
                    log_abd += -700.0
                else:
                    log_abd += math.log(prob)
                labels_per_ex.append(l_idxs)
                labels_flat.extend(l_idxs)

            if not feasible:
                continue

            total_log_score = log_abd + log_p_prog
            if total_log_score > best_log_score:
                best_log_score = total_log_score
                best_result = AbductionResult(
                    program=prog,
                    labels_per_example=labels_per_ex,
                    labels_flat=labels_flat,
                    abd_prob=float(math.exp(max(log_abd, -700.0))),
                    prog_prob=p_prog,
                    total_score=float(math.exp(max(total_log_score, -700.0))),
                )

        return best_result
