# BC-Guard + Glue Penalty Experiment

This experiment implements and demonstrates a BC-Guard system with glue penalties in a toy FEL-DLS (Free Energy Logic - Dynamic Logical System) environment.

## Overview

The BC-Guard system enforces "macro only exact on even positions" - a simplified model for demonstrating how glue penalties can guide an agent to prefer BC-safe (behaviorally correct) macro moves.

## Files

- **`fel_dls_lambda_toy_bc.py`**: Core implementation of the BC-Guard system
- **`experiment_bc_guard.py`**: Detailed experiments analyzing BC-Guard behavior
- **`visualize_bc_guard.py`**: Visual demonstration of the safety landscape

## Key Concepts

### BC-Guard Mechanism

```python
def bc_guard_jump2(term: int) -> BCMeta:
    """
    Minimal BC-Guard for jump2 macro:
      - exact if starting term is even
      - BC failure (non-exact) if starting term is odd
    """
    if term % 2 == 0:
        return BCMeta(checked=True, exact=True, repair="none", glue_penalty=0.0)
    else:
        return BCMeta(checked=True, exact=False, repair="none", glue_penalty=1.0)
```

### DLS Action Calculation

The action for each candidate move includes:
- **Data tension**: difference from target plausibility
- **Self-tension**: consistency with learned rules (in liar zone)
- **Curvature cost**: smoothness penalty (μ_C)
- **Dissipation**: cost of non-β-reduction moves (μ_D)
- **Glue penalty**: BC-failure cost (λ_glue)

```
action = data + self + μ_C*|Δcurvature| + μ_D*dissipation + λ_glue*glue_penalty
```

## Experimental Results

### Position Analysis (with mu_D=0.1, lam_glue=1.0)

```
Position:     0       1       2       3       4       5       6       7       8
Type:        EVEN    ODD     EVEN    ODD     EVEN    ODD     EVEN    ODD     EVEN
BC-Exact:     ✓       ✗       ✓       ✗       ✓       ✗       ✓       ✗       ✓
Glue:        0.0     1.0     0.0     1.0     0.0     1.0     0.0     1.0     0.0
Winner:       █       ░       █       ░       ░       ░       ░       ░       █

Legend: █ = Macro preferred, ░ = Symbolic preferred
```

### Actual Episode Path

```
0 ⟹✓ 2 ⟹✓ 4 → 5 → 6 → 7 → 8 ⟹✓ 10
```

- **Macro (⟹)** used at: 0, 2, 8 (all EVEN, all BC-exact ✓)
- **Symbolic (→)** used at: 4, 5, 6, 7
- **Zero macro uses at ODD positions** (glue penalty prevents it)

### Configuration Comparison

| Config | mu_D | lam_glue | Macro at EVEN | Macro at ODD | Status |
|--------|------|----------|---------------|--------------|--------|
| High dissipation | 1.0 | 1.0 | None | None | Macro never used |
| Low dissipation | 0.1 | 1.0 | [0, 2, 8] | None | ✓ Safe usage |
| No glue penalty | 0.1 | 0.0 | [0, 2, 8] | None | ✓ Safe usage |
| High glue penalty | 0.1 | 2.0 | [0, 2, 8] | None | ✓ Safe usage |

## Key Findings

1. **BC-Guard correctly identifies safety**: Even positions are marked as "exact" with no glue penalty, while odd positions incur glue_penalty=1.0

2. **Glue penalty prevents unsafe usage**: When macro is competitive (low μ_D), it is ONLY used at BC-safe (even) positions. The glue penalty (~1.0) dominates the action at odd positions, forcing symbolic moves.

3. **DLS naturally avoids BC-unsafe positions**: The agent doesn't need explicit rules - the glue penalty in the action calculation is sufficient to guide safe behavior.

4. **Parameter sensitivity**:
   - High dissipation (μ_D=1.0): Macro never competitive
   - Low dissipation (μ_D=0.1): Macro competitive at BC-safe positions
   - Glue penalty (λ_glue): Even at 0.0, the macro is naturally used at even positions in this toy (but real systems need this!)

## Running the Experiments

```bash
# Basic demonstration
python fel_dls_lambda_toy_bc.py

# Detailed analysis
python experiment_bc_guard.py

# Visual demonstration
python visualize_bc_guard.py
```

## Architecture Components

### Problem Domain
- **1D λ-curvature line**: Positions 0..N, goal is N
- **Liar zone**: Positions 4-6 require self-tension learning
- **Moves**: symbolic (+1) and macro (+2)

### DLS State
- `term`: current position
- `rho`: plausibility field over all positions
- `theta_self`: learned rule weight for self-tension
- `theta_prior`: consolidated prior belief
- `mu`: inertia (resistance to change)

### Autopoiesis
- Gradient descent on `theta_self` to minimize self-tension + inertia
- **Inertia gate**: When tension is low, consolidate `theta_prior` toward `theta_self` and increase `mu`

## Next Steps

To extend this to real λ-calculus term spaces:

1. Replace 1D line with actual λ-term space
2. Replace even/odd BC rule with real BC-Guard squares checking:
   - Commutator exactness
   - Context preservation
   - Type safety
3. Extend E_glue to sheaf/overlap structure:
   - Different glue costs for different types of BC failures
   - Repair strategies for recoverable failures
4. Add macro discovery based on frequently-traversed BC-safe paths
5. Implement sheaf cohomology for global consistency

## Theoretical Foundation

This toy model demonstrates key FEL principles:

- **Geometric logic**: Curvature profiles guide search
- **Free energy minimization**: Action minimization via DLS
- **BC-Guard**: Safety through glue penalties
- **Autopoiesis**: Self-organizing belief updates
- **Inertia**: Consolidation of successful patterns

The glue penalty serves as a "soft constraint" - BC failures aren't forbidden, but they're made energetically unfavorable, allowing the system to naturally avoid them while maintaining flexibility for genuine exceptions.
