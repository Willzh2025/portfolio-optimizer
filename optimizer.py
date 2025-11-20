"""
Optimization Engine: Portfolio optimization using Gurobi (for advanced features)
"""
import numpy as np
from typing import Tuple, Optional
try:
    import gurobipy as gp
    from gurobipy import GRB
    GUROBI_AVAILABLE = True
except ImportError:
    GUROBI_AVAILABLE = False
    print("Warning: Gurobi not available. Install with: pip install gurobipy")


def optimize_portfolio_gurobi(
    expected_returns: np.ndarray,
    cov_matrix: np.ndarray,
    target_return: float,
    bounds: Optional[Tuple] = None,
    cardinality_constraint: Optional[int] = None,
    min_position: float = 0.0
) -> Tuple[np.ndarray, dict]:
    """
    Find minimum variance portfolio using Gurobi (supports cardinality constraints)
    
    Args:
        expected_returns: Annualized expected returns
        cov_matrix: Annualized covariance matrix
        target_return: Target annual return
        bounds: Optional bounds for weights
        cardinality_constraint: Optional limit on number of stocks to hold
        min_position: Minimum position size if stock is held
    
    Returns:
        Tuple of (optimal_weights, result_dict)
    """
    if not GUROBI_AVAILABLE:
        raise ImportError("Gurobi is not available. Use optimizer_scipy instead.")
    
    n_assets = len(expected_returns)
    
    # Create model
    model = gp.Model("PortfolioOptimization")
    model.setParam('OutputFlag', 0)  # Suppress output
    
    # Decision variables: portfolio weights
    w = model.addVars(n_assets, lb=0.0, ub=1.0, name="weights")
    
    # Objective: minimize portfolio variance = w^T Σ w
    # Convert to quadratic form: sum_i sum_j w_i * cov_matrix[i,j] * w_j
    obj = gp.QuadExpr()
    for i in range(n_assets):
        for j in range(n_assets):
            obj += w[i] * cov_matrix[i, j] * w[j]
    
    model.setObjective(obj, GRB.MINIMIZE)
    
    # Constraint 1: Fully invested (weights sum to 1)
    model.addConstr(gp.quicksum(w[i] for i in range(n_assets)) == 1, "fully_invested")
    
    # Constraint 2: Achieve target return
    model.addConstr(
        gp.quicksum(w[i] * expected_returns[i] for i in range(n_assets)) >= target_return,
        "target_return"
    )
    
    # Optional: Cardinality constraint (hold exactly N stocks)
    if cardinality_constraint is not None:
        # Binary variables: z_i = 1 if stock i is held
        z = model.addVars(n_assets, vtype=GRB.BINARY, name="hold_stock")
        
        # If z_i = 0, then w_i must be 0
        for i in range(n_assets):
            model.addConstr(w[i] <= z[i], f"zero_if_not_held_{i}")
        
        # If z_i = 1, then w_i >= min_position
        if min_position > 0:
            for i in range(n_assets):
                model.addConstr(w[i] >= min_position * z[i], f"min_position_{i}")
        
        # Exactly N stocks held
        model.addConstr(
            gp.quicksum(z[i] for i in range(n_assets)) == cardinality_constraint,
            "cardinality"
        )
    
    # Optional: Custom bounds
    if bounds is not None:
        for i in range(n_assets):
            if bounds[i][0] is not None:
                w[i].lb = bounds[i][0]
            if bounds[i][1] is not None:
                w[i].ub = bounds[i][1]
    
    # Solve
    model.optimize()
    
    if model.status != GRB.OPTIMAL:
        raise ValueError(f"Optimization failed with status: {model.status}")
    
    # Extract solution
    optimal_weights = np.array([w[i].x for i in range(n_assets)])
    
    # Compute portfolio statistics
    portfolio_return = optimal_weights @ expected_returns
    portfolio_variance = optimal_weights @ cov_matrix @ optimal_weights
    portfolio_std = np.sqrt(portfolio_variance)
    
    result_dict = {
        'weights': optimal_weights,
        'return': portfolio_return,
        'variance': portfolio_variance,
        'std': portfolio_std,
        'success': True,
        'status': model.status
    }
    
    return optimal_weights, result_dict

