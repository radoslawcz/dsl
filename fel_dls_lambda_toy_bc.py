#!/usr/bin/env python
"""
FEL–DLS toy domain with BC-Guard & glue penalty

- Same 1D "λ-curvature line" as before: positions 0..N, goal is N.
- Moves:
    - symbolic: +1
    - macro: +2  (subject to BC-Guard)
- BC-Guard:
    - jump2 is "exact" only at even positions.
    - using jump2 at an odd position is considered a BC failure
      and incurs a glue penalty E_glue > 0.
- DLS:
    - data tension at current term
    - self-tension in liar zone (controlled by theta_self)
    - curvature loss (smoothness on rho)
    - inertia loss (theta_self vs theta_prior, weighted by mu)
    - action for each move = data + self + μ_C * |Δcurvature| + μ_D * diss + λ_glue * glue_penalty
- Autopoiesis:
    - gradient descent step on theta_self (self + inertia),
    - inertia gate consolidates theta_prior and increases mu when tension is low.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Tuple


Route = Literal["symbolic", "macro"]


# ---------------------------------------------------------------------
# Toy domain: "lambda curvature line"
# ---------------------------------------------------------------------

@dataclass
class LambdaToyProblem:
    N: int = 10
    liar_lo: int = 4
    liar_hi: int = 6

    @property
    def id(self) -> str:
        return f"lambda_line_N{self.N}"

    @property
    def domain(self) -> str:
        return "proof"

    def initial_term(self) -> int:
        return 0

    def goal_term(self) -> int:
        return self.N

    def targets(self, term: int) -> float:
        """Target plausibility at position term."""
        if term == 0:
            return 0.0
        if term == self.N:
            return 1.0
        return 0.5  # neutral elsewhere

    def is_liar_zone(self, term: int) -> bool:
        return self.liar_lo <= term <= self.liar_hi

    def is_goal(self, term: int) -> bool:
        return term == self.goal_term()


# ---------------------------------------------------------------------
# Geometric logic: curvature, work, dissipation, topology (toy)
# ---------------------------------------------------------------------

def curvature(term: int, N: int) -> float:
    """
    Toy curvature profile:
      - mostly decreasing with term,
      - bump in liar zone to create a local "hill".
    """
    base = 1.0 - 0.1 * term  # linear decrease
    if 4 <= term <= 6:
        base += 0.3
    return base


def curvature_stats(term: int, N: int) -> Dict[str, float]:
    c = curvature(term, N)
    return {"mean": c, "p95": c}


def work(step_index: int) -> float:
    """Total 'work' done so far: just number of moves."""
    return float(step_index)


def dissipation(prev_term: int, new_term: int) -> float:
    """
    Toy dissipation:
      - 0 for +1 (regular β-reduction),
      - small positive for +2 (macro).
    """
    delta = new_term - prev_term
    if delta == 1:
        return 0.0
    if delta == 2:
        return 0.2
    return 0.5  # anything else is weird


def topo_penalty(term: int) -> float:
    """No real holes in 1D; we just say 0."""
    return 0.0


def holonomy(term_history: List[int], N: int) -> float:
    """Loop "holonomy": sum of |curvature differences| along the path."""
    if len(term_history) < 2:
        return 0.0
    s = 0.0
    for a, b in zip(term_history[:-1], term_history[1:]):
        s += abs(curvature(a, N) - curvature(b, N))
    return s


# ---------------------------------------------------------------------
# BC-Guard (toy)
# ---------------------------------------------------------------------

@dataclass
class BCMeta:
    checked: bool
    exact: bool
    repair: str
    glue_penalty: float


def bc_guard_jump2(term: int) -> BCMeta:
    """
    Minimal BC-Guard for jump2 macro:
      - exact if starting term is even,
      - BC failure (non-exact) if starting term is odd.
    """
    if term % 2 == 0:
        # exact square, no glue penalty
        return BCMeta(checked=True, exact=True, repair="none", glue_penalty=0.0)
    else:
        # BC failure: we flag it and impose a glue penalty
        return BCMeta(checked=True, exact=False, repair="none", glue_penalty=1.0)


# ---------------------------------------------------------------------
# DLS pieces for the toy
# ---------------------------------------------------------------------

@dataclass
class DLSState:
    term: int
    rho: List[float]        # plausibility field over positions 0..N
    theta_self: float       # rule weight for liar-zone self-tension
    theta_prior: float
    mu: float               # inertia
    step_index: int = 0     # how many moves done
    term_history: List[int] = None

    def __post_init__(self):
        if self.term_history is None:
            self.term_history = [self.term]


@dataclass
class DLSEnergies:
    E_data: float
    E_self: float
    E_glue: float
    E_curv: float
    E_inertia: float

    @property
    def total(self) -> float:
        return self.E_data + self.E_self + self.E_glue + self.E_curv + self.E_inertia


@dataclass
class FELConfig:
    mu_W: float = 0.1
    mu_D: float = 1.0
    mu_C: float = 0.5
    tau_topo: float = 0.0
    # DLS weights
    lam_glue: float = 1.0
    lam_curv: float = 0.1
    lam_inertia: float = 0.1
    # autopoiesis
    lr_theta: float = 0.05
    # inertia gate
    tension_threshold: float = 0.02
    inertia_growth: float = 0.1
    inertia_max: float = 5.0


def init_dls_state(problem: LambdaToyProblem) -> DLSState:
    rho = [i / problem.N for i in range(problem.N + 1)]  # simple linear plausibility
    theta_self = 1.0
    theta_prior = 1.0
    mu = 0.1
    return DLSState(
        term=problem.initial_term(),
        rho=rho,
        theta_self=theta_self,
        theta_prior=theta_prior,
        mu=mu,
    )


def dls_data_tension(state: DLSState, problem: LambdaToyProblem) -> float:
    """Squared error between rho[term] and target[term]."""
    t = state.term
    diff = state.rho[t] - problem.targets(t)
    return diff * diff


def dls_self_tension(state: DLSState, problem: LambdaToyProblem) -> float:
    """Self-tension in liar zone around ρ≈0.5, scaled by theta_self."""
    t = state.term
    if not problem.is_liar_zone(t):
        return 0.0
    diff = state.rho[t] - 0.5
    return state.theta_self * diff * diff


def dls_curvature_loss(state: DLSState, problem: LambdaToyProblem) -> float:
    """Smoothness penalty over rho; independent of current term (toy)."""
    loss = 0.0
    for i in range(len(state.rho) - 1):
        diff = state.rho[i + 1] - state.rho[i]
        loss += diff * diff
    return 0.01 * loss  # small weight


def dls_inertia_loss(state: DLSState) -> float:
    """Quadratic penalty for deviating from theta_prior, scaled by mu."""
    diff = state.theta_self - state.theta_prior
    return state.mu * diff * diff


def dls_path_action(
    prev_state: DLSState,
    new_term: int,
    problem: LambdaToyProblem,
    cfg: FELConfig,
    glue_penalty: float = 0.0,
) -> float:
    """
    DLS action for a candidate move:
      - data tension at new term
      - self-tension at new term
      - curvature change
      - dissipation for the jump
      - glue penalty (if BC failure)
    """
    t_old = prev_state.term
    t_new = new_term

    # data + self at new term
    rho_new = prev_state.rho[t_new]
    target_new = problem.targets(t_new)
    data_new = (rho_new - target_new) ** 2

    if problem.is_liar_zone(t_new):
        self_new = prev_state.theta_self * (rho_new - 0.5) ** 2
    else:
        self_new = 0.0

    # curvature change cost
    c_old = curvature(t_old, problem.N)
    c_new = curvature(t_new, problem.N)
    curv_cost = abs(c_new - c_old)

    # dissipation cost
    diss = dissipation(t_old, t_new)

    action = (
        data_new
        + self_new
        + cfg.mu_C * curv_cost
        + cfg.mu_D * diss
        + cfg.lam_glue * glue_penalty
    )
    return action


def dls_autopoiesis_update(
    state: DLSState,
    problem: LambdaToyProblem,
    cfg: FELConfig,
) -> DLSState:
    """
    Update theta_self by gradient descent on (self + inertia) for current term.
    rho is fixed in this toy.
    """
    t = state.term
    grad = 0.0

    # ∂/∂θ_self of self_tension = (rho - 0.5)^2 in liar zone
    if problem.is_liar_zone(t):
        diff = state.rho[t] - 0.5
        grad += diff * diff

    # ∂/∂θ_self of inertia_loss = 2 * mu * (theta_self - theta_prior)
    grad += 2.0 * state.mu * (state.theta_self - state.theta_prior)

    new_theta = state.theta_self - cfg.lr_theta * grad

    # inertia gate: if tension low enough, pull theta_prior toward theta and increase mu
    E_tension = dls_data_tension(state, problem) + dls_self_tension(state, problem)
    new_theta_prior = state.theta_prior
    new_mu = state.mu

    if E_tension < cfg.tension_threshold:
        alpha = 0.2
        new_theta_prior = (1 - alpha) * state.theta_prior + alpha * new_theta
        new_mu = min(cfg.inertia_max, state.mu + cfg.inertia_growth)

    state.theta_self = new_theta
    state.theta_prior = new_theta_prior
    state.mu = new_mu
    return state


# ---------------------------------------------------------------------
# Macro portfolio (toy)
# ---------------------------------------------------------------------

@dataclass
class Macro:
    name: str
    delta: int  # how far to jump


class MacroPortfolio:
    def __init__(self) -> None:
        self.macros: List[Macro] = []
        self._use_counts: Dict[str, int] = {}
        self._new_today: int = 0

    def add_macro(self, macro: Macro) -> None:
        self.macros.append(macro)
        self._use_counts[macro.name] = 0
        self._new_today += 1

    def available_macros(self, term: int, problem: LambdaToyProblem) -> List[Macro]:
        """Allow jump2 if term+2 <= N; BC-Guard is checked separately."""
        out = []
        for m in self.macros:
            if term + m.delta <= problem.N:
                out.append(m)
        return out

    def record_use(self, macro: Macro) -> None:
        self._use_counts[macro.name] += 1

    def reuse_rate(self) -> float:
        if not self._use_counts:
            return 0.0
        total_uses = sum(self._use_counts.values())
        return total_uses / max(1, len(self._use_counts))

    def count(self) -> int:
        return len(self.macros)

    def new_today(self) -> int:
        return self._new_today


# ---------------------------------------------------------------------
# FEL–DLS core loop for the toy domain (with BC-Guard)
# ---------------------------------------------------------------------

class FELDLSLambdaToy:
    def __init__(self, cfg: FELConfig, portfolio: MacroPortfolio):
        self.cfg = cfg
        self.portfolio = portfolio

    def run_episode(self, problem: LambdaToyProblem, learn_macros: bool = False) -> Dict[str, Any]:
        """
        Run one path from 0 to N with DLS-based decisions and BC-Guard.
        If learn_macros=True and we reach the goal, we "discover" a +2 macro.
        """
        state = init_dls_state(problem)
        max_steps = 64
        logs = []

        for step in range(max_steps):
            t = state.term
            if problem.is_goal(t):
                break

            # 1) Geometry stats
            geo = curvature_stats(t, problem.N)
            W = work(state.step_index)
            topo = topo_penalty(t)
            hol = holonomy(state.term_history, problem.N)

            # 2) DLS energies at current state (for logging)
            E_data = dls_data_tension(state, problem)
            E_self = dls_self_tension(state, problem)
            E_curv = dls_curvature_loss(state, problem)
            E_inertia = dls_inertia_loss(state)
            # Glue is "per move" here; we'll log the one associated with chosen move.
            E_glue = 0.0

            # 3) Candidate 1: symbolic +1 (no BC, glue=0)
            term_sym = min(problem.N, t + 1)
            action_sym = dls_path_action(
                prev_state=state,
                new_term=term_sym,
                problem=problem,
                cfg=self.cfg,
                glue_penalty=0.0,
            )

            # 4) Candidate 2: macro +2 with BC-Guard
            macros = self.portfolio.available_macros(t, problem)
            use_macro = False
            chosen_macro = None
            term_macro = None
            action_macro = float("inf")
            bc_meta_macro: BCMeta | None = None

            if macros:
                chosen_macro = macros[0]  # only one macro in this toy
                term_macro = min(problem.N, t + chosen_macro.delta)
                bc_meta_macro = bc_guard_jump2(t)
                action_macro = dls_path_action(
                    prev_state=state,
                    new_term=term_macro,
                    problem=problem,
                    cfg=self.cfg,
                    glue_penalty=bc_meta_macro.glue_penalty,
                )

            # 5) Choose move (lower action wins)
            if action_macro < action_sym:
                route: Route = "macro"
                next_term = term_macro
                action = action_macro
                E_glue = bc_meta_macro.glue_penalty if bc_meta_macro else 0.0
                bc_meta = bc_meta_macro
            else:
                route = "symbolic"
                next_term = term_sym
                action = action_sym
                E_glue = 0.0
                bc_meta = BCMeta(checked=False, exact=True, repair="none", glue_penalty=0.0)

            # 6) Apply move
            prev_term = state.term
            state.term = next_term
            state.term_history.append(next_term)
            state.step_index += 1

            if route == "macro" and chosen_macro is not None:
                self.portfolio.record_use(chosen_macro)

            # 7) Autopoiesis update on theta_self + inertia gate
            state = dls_autopoiesis_update(state, problem, self.cfg)

            # 8) Log this step
            energies = DLSEnergies(E_data, E_self, E_glue, E_curv, E_inertia)
            logs.append({
                "step": step,
                "term": t,
                "next_term": next_term,
                "route": route,
                "action": action,
                "curvature": geo["mean"],
                "bc_checked": bc_meta.checked,
                "bc_exact": bc_meta.exact,
                "bc_repair": bc_meta.repair,
                "E_glue": E_glue,
                "E_data": E_data,
                "E_self": E_self,
                "E_inertia": E_inertia,
                "theta_self": state.theta_self,
                "theta_prior": state.theta_prior,
                "mu": state.mu,
                "W": W,
                "topo": topo,
                "holonomy": hol,
            })

            if problem.is_goal(state.term):
                break

        # optional: macro discovery after first run
        if learn_macros and problem.is_goal(state.term) and self.portfolio.count() == 0:
            self.portfolio.add_macro(Macro(name="jump2", delta=2))

        return {
            "logs": logs,
            "reached_goal": problem.is_goal(state.term),
            "final_term": state.term,
            "steps": state.step_index,
        }


# ---------------------------------------------------------------------
# Demo / entrypoint
# ---------------------------------------------------------------------

def main():
    problem = LambdaToyProblem(N=10, liar_lo=4, liar_hi=6)
    cfg = FELConfig()
    portfolio = MacroPortfolio()
    core = FELDLSLambdaToy(cfg, portfolio)

    print("Episode 1: no macros yet (pure +1 steps, DLS learning theta_self)")
    result1 = core.run_episode(problem, learn_macros=True)
    print(f"  reached_goal={result1['reached_goal']}, steps={result1['steps']}")
    print("  last few steps:")
    for row in result1["logs"][-5:]:
        print("   ", row)

    print("\nPortfolio after episode 1:")
    print("  macros:", [m.name for m in portfolio.macros])

    print("\nEpisode 2: +2 macro with BC-Guard (exact on even, glue penalty on odd)")
    result2 = core.run_episode(problem, learn_macros=False)
    print(f"  reached_goal={result2['reached_goal']}, steps={result2['steps']}")
    print("  all steps (route, term, bc, glue):")
    for row in result2["logs"]:
        print("   ", {
            "step": row["step"],
            "term": row["term"],
            "next_term": row["next_term"],
            "route": row["route"],
            "bc_exact": row["bc_exact"],
            "E_glue": row["E_glue"],
            "action": row["action"],
        })

    print("\nMacro stats:")
    print("  count:", portfolio.count())
    print("  reuse_rate:", portfolio.reuse_rate())
    print("  new_today:", portfolio.new_today())


if __name__ == "__main__":
    main()
