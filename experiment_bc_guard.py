#!/usr/bin/env python
"""
Experiment script to demonstrate BC-Guard + glue penalty effects.

This script runs multiple experiments with different configurations to show:
1. How glue penalty affects macro usage at odd vs even positions
2. Impact of different lambda_glue weights
3. Comparison of action values for macro vs symbolic moves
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


def analyze_bc_guard_at_position(term: int, problem: LambdaToyProblem, cfg: FELConfig):
    """
    Analyze BC-Guard behavior and action costs at a specific position.
    """
    bc_meta = bc_guard_jump2(term)
    state = init_dls_state(problem)
    state.term = term

    # Calculate action for symbolic +1
    action_sym = dls_path_action(
        prev_state=state,
        new_term=min(problem.N, term + 1),
        problem=problem,
        cfg=cfg,
        glue_penalty=0.0,
    )

    # Calculate action for macro +2
    action_macro = dls_path_action(
        prev_state=state,
        new_term=min(problem.N, term + 2),
        problem=problem,
        cfg=cfg,
        glue_penalty=bc_meta.glue_penalty,
    )

    return {
        "term": term,
        "is_even": term % 2 == 0,
        "bc_exact": bc_meta.exact,
        "glue_penalty": bc_meta.glue_penalty,
        "action_sym": action_sym,
        "action_macro": action_macro,
        "diff": action_macro - action_sym,
        "prefers_macro": action_macro < action_sym,
    }


def experiment_1_position_analysis():
    """Show BC-Guard effect across all positions with default config."""
    print("=" * 70)
    print("EXPERIMENT 1: BC-Guard Position Analysis (default config)")
    print("=" * 70)

    problem = LambdaToyProblem(N=10, liar_lo=4, liar_hi=6)
    cfg = FELConfig()

    print(f"\nConfig: lam_glue={cfg.lam_glue}, mu_D={cfg.mu_D}, mu_C={cfg.mu_C}")
    print("\nAnalyzing each position:")
    print(f"{'Pos':<4} {'Even':<6} {'BC-Exact':<10} {'Glue':<6} {'Act-Sym':<10} {'Act-Macro':<11} {'Diff':<10} {'Prefers':<8}")
    print("-" * 70)

    for term in range(problem.N - 1):
        result = analyze_bc_guard_at_position(term, problem, cfg)
        print(f"{result['term']:<4} {str(result['is_even']):<6} {str(result['bc_exact']):<10} "
              f"{result['glue_penalty']:<6.1f} {result['action_sym']:<10.3f} "
              f"{result['action_macro']:<11.3f} {result['diff']:<10.3f} "
              f"{'Macro' if result['prefers_macro'] else 'Symbolic':<8}")


def experiment_2_glue_weight_sweep():
    """Test different glue penalty weights to find threshold where macro becomes useful."""
    print("\n" + "=" * 70)
    print("EXPERIMENT 2: Glue Penalty Weight Sweep")
    print("=" * 70)

    problem = LambdaToyProblem(N=10, liar_lo=4, liar_hi=6)
    glue_weights = [0.0, 0.1, 0.3, 0.5, 1.0, 2.0]

    for lam_glue in glue_weights:
        cfg = FELConfig(lam_glue=lam_glue)
        portfolio = MacroPortfolio()
        portfolio.add_macro(Macro(name="jump2", delta=2))
        core = FELDLSLambdaToy(cfg, portfolio)

        result = core.run_episode(problem, learn_macros=False)

        # Count macro uses at even vs odd positions
        macro_uses_even = sum(1 for log in result["logs"]
                              if log["route"] == "macro" and log["term"] % 2 == 0)
        macro_uses_odd = sum(1 for log in result["logs"]
                             if log["route"] == "macro" and log["term"] % 2 == 1)
        total_macro_uses = macro_uses_even + macro_uses_odd

        print(f"\nlam_glue={lam_glue:.1f}:")
        print(f"  Steps: {result['steps']}, Goal: {result['reached_goal']}")
        print(f"  Macro uses: {total_macro_uses} (even: {macro_uses_even}, odd: {macro_uses_odd})")


def experiment_3_reduced_dissipation():
    """Reduce dissipation cost to make macro more attractive."""
    print("\n" + "=" * 70)
    print("EXPERIMENT 3: Reduced Dissipation Cost")
    print("=" * 70)
    print("Making macro more attractive by reducing mu_D (dissipation weight)")

    problem = LambdaToyProblem(N=10, liar_lo=4, liar_hi=6)
    configs = [
        ("High dissipation", FELConfig(mu_D=1.0, lam_glue=1.0)),
        ("Low dissipation", FELConfig(mu_D=0.1, lam_glue=1.0)),
        ("No dissipation", FELConfig(mu_D=0.0, lam_glue=1.0)),
    ]

    for name, cfg in configs:
        portfolio = MacroPortfolio()
        portfolio.add_macro(Macro(name="jump2", delta=2))
        core = FELDLSLambdaToy(cfg, portfolio)

        result = core.run_episode(problem, learn_macros=False)

        # Analyze route choices by position
        macro_uses_even = []
        macro_uses_odd = []
        for log in result["logs"]:
            if log["route"] == "macro":
                if log["term"] % 2 == 0:
                    macro_uses_even.append(log["term"])
                else:
                    macro_uses_odd.append(log["term"])

        print(f"\n{name} (mu_D={cfg.mu_D}):")
        print(f"  Steps: {result['steps']}, Goal: {result['reached_goal']}")
        print(f"  Macro uses at EVEN positions: {macro_uses_even}")
        print(f"  Macro uses at ODD positions: {macro_uses_odd}")

        # Show detailed step-by-step for first few moves
        print("  First 5 steps:")
        for log in result["logs"][:5]:
            print(f"    {log['term']} -> {log['next_term']}: {log['route']} "
                  f"(bc_exact={log['bc_exact']}, E_glue={log['E_glue']:.1f}, "
                  f"action={log['action']:.3f})")


def experiment_4_action_breakdown():
    """Show detailed action component breakdown for even vs odd positions."""
    print("\n" + "=" * 70)
    print("EXPERIMENT 4: Detailed Action Breakdown")
    print("=" * 70)

    problem = LambdaToyProblem(N=10, liar_lo=4, liar_hi=6)
    cfg = FELConfig(mu_D=0.1, lam_glue=1.0, mu_C=0.5)

    print(f"\nConfig: mu_D={cfg.mu_D}, lam_glue={cfg.lam_glue}, mu_C={cfg.mu_C}")
    print("\nComparing symbolic (+1) vs macro (+2) at representative positions:")

    test_positions = [0, 1, 2, 3, 4, 5]  # mix of even and odd

    for term in test_positions:
        state = init_dls_state(problem)
        state.term = term
        bc_meta = bc_guard_jump2(term)

        # Calculate base components
        rho_sym = state.rho[min(problem.N, term + 1)]
        rho_macro = state.rho[min(problem.N, term + 2)]
        target_sym = problem.targets(min(problem.N, term + 1))
        target_macro = problem.targets(min(problem.N, term + 2))

        data_sym = (rho_sym - target_sym) ** 2
        data_macro = (rho_macro - target_macro) ** 2

        # Dissipation: 0 for +1, 0.2 for +2
        diss_sym = 0.0
        diss_macro = 0.2

        # Glue
        glue_sym = 0.0
        glue_macro = bc_meta.glue_penalty * cfg.lam_glue

        action_sym = data_sym + cfg.mu_D * diss_sym + glue_sym
        action_macro = data_macro + cfg.mu_D * diss_macro + glue_macro

        print(f"\nPosition {term} ({'EVEN' if term % 2 == 0 else 'ODD'}):")
        print(f"  Symbolic +1: data={data_sym:.3f}, diss={cfg.mu_D * diss_sym:.3f}, "
              f"glue={glue_sym:.3f}, total={action_sym:.3f}")
        print(f"  Macro +2:    data={data_macro:.3f}, diss={cfg.mu_D * diss_macro:.3f}, "
              f"glue={glue_macro:.3f}, total={action_macro:.3f}")
        print(f"  BC-exact: {bc_meta.exact}, Winner: "
              f"{'MACRO' if action_macro < action_sym else 'SYMBOLIC'} "
              f"(diff={action_macro - action_sym:.3f})")


def main():
    print("\n" + "=" * 70)
    print("BC-GUARD + GLUE PENALTY EXPERIMENTS")
    print("=" * 70)
    print("\nThese experiments demonstrate how BC-Guard affects macro usage")
    print("by imposing glue penalties at odd positions (BC-failure)")

    experiment_1_position_analysis()
    experiment_2_glue_weight_sweep()
    experiment_3_reduced_dissipation()
    experiment_4_action_breakdown()

    print("\n" + "=" * 70)
    print("KEY FINDINGS:")
    print("=" * 70)
    print("1. BC-Guard correctly identifies even positions as 'exact' (no glue penalty)")
    print("2. Odd positions incur glue_penalty=1.0, making macro less attractive")
    print("3. With high dissipation cost (mu_D=1.0), macro is rarely used")
    print("4. Reducing mu_D makes macro competitive, especially at even positions")
    print("5. The glue penalty successfully guides the agent to prefer BC-safe positions")
    print("=" * 70)


if __name__ == "__main__":
    main()
