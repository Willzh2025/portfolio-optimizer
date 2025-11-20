"""
Optimization Engine: Portfolio optimization using scipy
"""
import numpy as np
from scipy.optimize import minimize
from typing import Tuple, Optional


def optimize_portfolio(
    expected_returns: np.ndarray,
    cov_matrix: np.ndarray,
    target_return: float,
    bounds: Optional[Tuple] = None
) -> Tuple[np.ndarray, dict]:
    """
    Find minimum variance portfolio for target return using scipy
    
    Mathematical Problem:
    Minimize: Portfolio Variance = w^T Σ w
    Subject to:
        - w^T μ ≥ r_target (achieve target return)
        - Σ w_i = 1 (fully invested)
        - w_i ≥ 0 (no short selling)
    
    Args:
        expected_returns: Annualized expected returns (array)
        cov_matrix: Annualized covariance matrix (2D array)
        target_return: Target annual return (float, e.g., 0.12 for 12%)
        bounds: Optional bounds for weights (default: (0, 1) for each asset)
    
    Returns:
        Tuple of (optimal_weights, result_dict)
        - optimal_weights: Optimal portfolio weights
        - result_dict: Dictionary with optimization results
    """
    n_assets = len(expected_returns)
    
    # Objective function: minimize portfolio variance
    def portfolio_variance(weights):
        return weights @ cov_matrix @ weights
    
    # Constraint 1: weights sum to 1 (fully invested)
    constraint_sum = {
        'type': 'eq',
        'fun': lambda w: np.sum(w) - 1
    }
    
    # Constraint 2: achieve target return
    constraint_return = {
        'type': 'ineq',
        'fun': lambda w: w @ expected_returns - target_return
    }
    
    constraints = [constraint_sum, constraint_return]
    
    # Bounds: no short selling (weights between 0 and 1)
    if bounds is None:
        bounds = tuple((0, 1) for _ in range(n_assets))
    
    # Initial guess: equal weights
    x0 = np.ones(n_assets) / n_assets
    
    # Solve optimization problem
    result = minimize(
        portfolio_variance,
        x0,
        method='SLSQP',
        bounds=bounds,
        constraints=constraints,
        options={'maxiter': 1000}
    )
    
    if not result.success:
        raise ValueError(f"Optimization failed: {result.message}")
    
    optimal_weights = result.x
    
    # Compute portfolio statistics
    portfolio_return = optimal_weights @ expected_returns
    portfolio_variance = optimal_weights @ cov_matrix @ optimal_weights
    portfolio_std = np.sqrt(portfolio_variance)
    
    result_dict = {
        'weights': optimal_weights,
        'return': portfolio_return,
        'variance': portfolio_variance,
        'std': portfolio_std,
        'success': result.success,
        'message': result.message
    }
    
    return optimal_weights, result_dict


def compute_efficient_frontier(
    expected_returns: np.ndarray,
    cov_matrix: np.ndarray,
    n_points: int = 50
) -> list:
    """
    Generate efficient frontier by solving optimization for multiple target returns
    
    Args:
        expected_returns: Annualized expected returns
        cov_matrix: Annualized covariance matrix
        n_points: Number of points on the efficient frontier
    
    Returns:
        List of dictionaries with return, risk, and weights for each point
    """
    min_return = expected_returns.min()
    max_return = expected_returns.max()
    
    # Generate target returns
    target_returns = np.linspace(min_return, max_return, n_points)
    
    frontier_results = []
    
    for target_ret in target_returns:
        try:
            weights, result_dict = optimize_portfolio(
                expected_returns,
                cov_matrix,
                target_ret
            )
            
            frontier_results.append({
                'return': result_dict['return'],
                'risk': result_dict['std'],
                'weights': weights
            })
        except:
            # Skip if optimization fails for this target return
            continue
    
    return frontier_results


def compute_risk_contribution(weights: np.ndarray, cov_matrix: np.ndarray) -> np.ndarray:
    """
    Compute risk contribution of each asset to portfolio risk
    
    Args:
        weights: Portfolio weights
        cov_matrix: Covariance matrix
    
    Returns:
        Array of risk contributions (as percentages)
    """
    portfolio_variance = weights @ cov_matrix @ weights
    portfolio_std = np.sqrt(portfolio_variance)
    
    # Marginal contribution to risk
    marginal_contrib = (cov_matrix @ weights) / portfolio_std
    
    # Risk contribution = weight * marginal contribution
    risk_contrib = weights * marginal_contrib
    
    # Convert to percentages
    risk_contrib_pct = (risk_contrib / portfolio_std) * 100
    
    return risk_contrib_pct

