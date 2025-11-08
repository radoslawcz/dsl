#!/usr/bin/env python
"""
Visualization of BC-Guard effects showing the "safety landscape"
for macro moves across even/odd positions.
"""

from fel_dls_lambda_toy_bc import (
    LambdaToyProblem,
    FELConfig,
    MacroPortfolio,
    FELDLSLambdaToy,
    Macro,
    bc_guard_jump2,
    init_dls_state,
    dls_path_action,
)


def visualize_bc_guard_safety():
    """
    Create ASCII visualization of BC-Guard safety across positions.
    """
    print("\n" + "=" * 80)
    print("BC-GUARD SAFETY LANDSCAPE VISUALIZATION")
    print("=" * 80)

    problem = LambdaToyProblem(N=10, liar_lo=4, liar_hi=6)
    cfg = FELConfig(mu_D=0.1, lam_glue=1.0)  # Config where macro is competitive

    print("\nPosition Analysis (0 to 9):")
    print("=" * 80)

    # Header
    print(f"\n{'Pos':<5} {'Type':<6} {'BC':<12} {'Glue':<8} {'Macro Action':<14} {'Sym Action':<12} {'Winner':<10}")
    print("-" * 80)

    positions_info = []
    for term in range(problem.N - 1):
        state = init_dls_state(problem)
        state.term = term
        bc_meta = bc_guard_jump2(term)

        action_sym = dls_path_action(
            prev_state=state,
            new_term=min(problem.N, term + 1),
            problem=problem,
            cfg=cfg,
            glue_penalty=0.0,
        )

        action_macro = dls_path_action(
            prev_state=state,
            new_term=min(problem.N, term + 2),
            problem=problem,
            cfg=cfg,
            glue_penalty=bc_meta.glue_penalty,
        )

        pos_type = "EVEN" if term % 2 == 0 else "ODD"
        bc_status = "EXACT ✓" if bc_meta.exact else "FAILURE ✗"
        winner = "MACRO" if action_macro < action_sym else "SYMBOLIC"

        positions_info.append({
            "term": term,
            "type": pos_type,
            "bc_exact": bc_meta.exact,
            "glue": bc_meta.glue_penalty,
            "action_macro": action_macro,
            "action_sym": action_sym,
            "winner": winner,
        })

        marker = "★" if winner == "MACRO" else "·"
        print(f"{term:<5} {pos_type:<6} {bc_status:<12} {bc_meta.glue_penalty:<8.1f} "
              f"{action_macro:<14.3f} {action_sym:<12.3f} {winner:<10} {marker}")

    # Visual map
    print("\n" + "=" * 80)
    print("VISUAL MAP: Macro Usage Pattern")
    print("=" * 80)
    print("\nPosition:  ", end="")
    for i in range(problem.N - 1):
        print(f"{i:^8}", end="")
    print()

    print("Type:      ", end="")
    for info in positions_info:
        print(f"{info['type']:^8}", end="")
    print()

    print("BC-Exact:  ", end="")
    for info in positions_info:
        symbol = "✓" if info['bc_exact'] else "✗"
        print(f"{symbol:^8}", end="")
    print()

    print("Glue:      ", end="")
    for info in positions_info:
        print(f"{info['glue']:^8.1f}", end="")
    print()

    print("Winner:    ", end="")
    for info in positions_info:
        symbol = "█" if info['winner'] == "MACRO" else "░"
        print(f"{symbol:^8}", end="")
    print()

    print("\nLegend: █ = Macro preferred, ░ = Symbolic preferred")

    # Run actual episode
    print("\n" + "=" * 80)
    print("ACTUAL EPISODE EXECUTION")
    print("=" * 80)

    portfolio = MacroPortfolio()
    portfolio.add_macro(Macro(name="jump2", delta=2))
    core = FELDLSLambdaToy(cfg, portfolio)
    result = core.run_episode(problem, learn_macros=False)

    print(f"\nReached goal: {result['reached_goal']}, Total steps: {result['steps']}")
    print("\nPath taken:")

    path_str = "0"
    for log in result["logs"]:
        arrow = "⟹" if log["route"] == "macro" else "→"
        bc_marker = "✓" if log["bc_exact"] else "✗"
        path_str += f" {arrow}{bc_marker} {log['next_term']}"

    print(path_str)

    print("\nDetailed step breakdown:")
    for i, log in enumerate(result["logs"]):
        route_str = f"{log['route'].upper():8}"
        bc_str = "✓" if log['bc_exact'] else "✗"
        glue_str = f"{log['E_glue']:.1f}"
        print(f"  Step {i}: {log['term']:2} → {log['next_term']:2}  {route_str}  "
              f"BC:{bc_str}  Glue:{glue_str:4}  Action:{log['action']:6.3f}")


def compare_configs():
    """Compare behavior with different configurations."""
    print("\n" + "=" * 80)
    print("CONFIGURATION COMPARISON")
    print("=" * 80)

    problem = LambdaToyProblem(N=10, liar_lo=4, liar_hi=6)

    configs = [
        ("Default (high diss)", FELConfig(mu_D=1.0, lam_glue=1.0)),
        ("Low dissipation", FELConfig(mu_D=0.1, lam_glue=1.0)),
        ("No glue penalty", FELConfig(mu_D=0.1, lam_glue=0.0)),
        ("High glue penalty", FELConfig(mu_D=0.1, lam_glue=2.0)),
    ]

    for name, cfg in configs:
        portfolio = MacroPortfolio()
        portfolio.add_macro(Macro(name="jump2", delta=2))
        core = FELDLSLambdaToy(cfg, portfolio)
        result = core.run_episode(problem, learn_macros=False)

        macro_at_even = [log['term'] for log in result['logs']
                         if log['route'] == 'macro' and log['term'] % 2 == 0]
        macro_at_odd = [log['term'] for log in result['logs']
                        if log['route'] == 'macro' and log['term'] % 2 == 1]

        print(f"\n{name}:")
        print(f"  mu_D={cfg.mu_D}, lam_glue={cfg.lam_glue}")
        print(f"  Steps: {result['steps']}, Goal: {result['reached_goal']}")
        print(f"  Macro at EVEN positions: {macro_at_even if macro_at_even else 'None'}")
        print(f"  Macro at ODD positions:  {macro_at_odd if macro_at_odd else 'None'}")

        if macro_at_odd:
            print("  ⚠️  WARNING: Macro used at ODD (BC-unsafe) positions!")
        elif macro_at_even:
            print("  ✓ SUCCESS: Macro only used at EVEN (BC-safe) positions!")
        else:
            print("  ℹ️  INFO: Macro never used (symbolic always preferred)")


def main():
    print("\n" + "=" * 80)
    print("BC-GUARD + GLUE PENALTY VISUALIZATION")
    print("=" * 80)
    print("\nThis visualization demonstrates how BC-Guard prevents macro usage")
    print("at 'unsafe' positions (odd numbers) through glue penalties.")
    print("\nKey Concept:")
    print("  - EVEN positions (0,2,4,6,8): BC-exact, glue_penalty=0.0")
    print("  - ODD positions (1,3,5,7,9):  BC-failure, glue_penalty=1.0")
    print("  - Agent learns to prefer macros only at BC-safe positions")

    visualize_bc_guard_safety()
    compare_configs()

    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print("""
The BC-Guard system successfully implements "macro only exact on even positions":

1. **BC-Guard Mechanism**:
   - Checks each macro move for "exactness"
   - Even positions: exact (glue_penalty = 0.0)
   - Odd positions: BC-failure (glue_penalty = 1.0)

2. **DLS Integration**:
   - Glue penalty is added to action calculation
   - action = data + self + μ_C*curv + μ_D*diss + λ_glue*glue_penalty
   - Higher action → less preferred

3. **Observed Behavior**:
   - With appropriate parameters (low μ_D), macro is competitive at even positions
   - Glue penalty (~1.0) dominates at odd positions, forcing symbolic moves
   - Agent naturally avoids BC-unsafe positions

4. **Next Steps**:
   - Replace toy 1D line with real λ-term space
   - Replace simple even/odd BC rule with real BC-Guard squares
   - Extend E_glue to sheaf/overlap structure
   - Add repair strategies for BC-failures
""")
    print("=" * 80)


if __name__ == "__main__":
    main()
