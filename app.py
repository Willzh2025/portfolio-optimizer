"""
Streamlit Portfolio Optimizer App
Main interface for portfolio optimization with visualizations
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
from data import fetch_stock_data, compute_returns, compute_statistics, get_stock_info
from optimizer_scipy import optimize_portfolio, compute_efficient_frontier, compute_risk_contribution

# Page configuration
st.set_page_config(
    page_title="Portfolio Optimizer",
    page_icon="📊",
    layout="wide"
)

# Title
st.title("📊 Portfolio Optimizer")
st.markdown("**Prescriptive Analytics: Find Optimal Portfolio Weights**")

# Sidebar for inputs
st.sidebar.header("⚙️ Portfolio Configuration")

# Stock tickers input
tickers_input = st.sidebar.text_area(
    "Stock Tickers (one per line)",
    value="AAPL\nMSFT\nGOOGL\nAMZN\nTSLA",
    height=100,
    help="Enter stock ticker symbols, one per line"
)

# Parse tickers
tickers = [t.strip().upper() for t in tickers_input.split('\n') if t.strip()]
tickers = list(set(tickers))  # Remove duplicates

if not tickers:
    st.error("Please enter at least one stock ticker.")
    st.stop()

# Date range
col1, col2 = st.sidebar.columns(2)
with col1:
    start_date = st.date_input(
        "Start Date",
        value=datetime.now() - timedelta(days=365*2),
        max_value=datetime.now()
    )
with col2:
    end_date = st.date_input(
        "End Date",
        value=datetime.now(),
        max_value=datetime.now()
    )

# Target return
target_return = st.sidebar.slider(
    "Target Annual Return (%)",
    min_value=0.0,
    max_value=30.0,
    value=12.0,
    step=0.5,
    help="Desired annual return for the portfolio"
) / 100  # Convert to decimal

# Optimization options
st.sidebar.subheader("Advanced Options")
show_efficient_frontier = st.sidebar.checkbox("Show Efficient Frontier", value=True)
show_risk_contribution = st.sidebar.checkbox("Show Risk Contribution", value=True)

# Main content area
if st.sidebar.button("🚀 Optimize Portfolio", type="primary"):
    with st.spinner("Fetching data and optimizing portfolio..."):
        try:
            # Fetch data
            prices = fetch_stock_data(tickers, str(start_date), str(end_date))
            
            if prices.empty:
                st.error("No data retrieved. Please check your ticker symbols and date range.")
                st.stop()
            
            # Compute returns and statistics
            returns = compute_returns(prices)
            expected_returns, cov_matrix, correlation_matrix = compute_statistics(returns)
            
            # Get stock info
            stock_info = get_stock_info(tickers)
            
            # Optimize portfolio
            optimal_weights, result = optimize_portfolio(
                expected_returns,
                cov_matrix,
                target_return
            )
            
            # Display results
            st.success("✅ Portfolio optimization completed!")
            
            # Key metrics
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Expected Return", f"{result['return']*100:.2f}%")
            with col2:
                st.metric("Portfolio Risk (Std)", f"{result['std']*100:.2f}%")
            with col3:
                st.metric("Sharpe Ratio", f"{(result['return']/result['std']):.2f}")
            with col4:
                st.metric("Number of Assets", len(tickers))
            
            # Create results DataFrame
            results_df = pd.DataFrame({
                'Ticker': tickers,
                'Weight (%)': optimal_weights * 100,
                'Expected Return (%)': expected_returns * 100,
                'Individual Risk (%)': np.sqrt(np.diag(cov_matrix)) * 100
            })
            
            # Merge with stock info
            results_df = results_df.merge(stock_info, on='Ticker', how='left')
            results_df = results_df.sort_values('Weight (%)', ascending=False)
            
            # Filter out zero-weight stocks for display
            results_df_display = results_df[results_df['Weight (%)'] > 0.01]
            
            # Main columns
            col1, col2 = st.columns([1, 1])
            
            with col1:
                st.subheader("📊 Optimal Portfolio Allocation")
                
                # Pie chart
                fig_pie = px.pie(
                    results_df_display,
                    values='Weight (%)',
                    names='Ticker',
                    title="Portfolio Weights",
                    hole=0.4
                )
                fig_pie.update_traces(textposition='inside', textinfo='percent+label')
                st.plotly_chart(fig_pie, use_container_width=True)
                
                # Table
                st.dataframe(
                    results_df_display[['Ticker', 'Name', 'Weight (%)', 'Expected Return (%)', 'Individual Risk (%)']].style.format({
                        'Weight (%)': '{:.2f}%',
                        'Expected Return (%)': '{:.2f}%',
                        'Individual Risk (%)': '{:.2f}%'
                    }),
                    use_container_width=True,
                    hide_index=True
                )
            
            with col2:
                st.subheader("📈 Portfolio Statistics")
                
                # Risk contribution chart
                if show_risk_contribution:
                    risk_contrib = compute_risk_contribution(optimal_weights, cov_matrix)
                    risk_df = pd.DataFrame({
                        'Ticker': tickers,
                        'Risk Contribution (%)': risk_contrib
                    })
                    risk_df = risk_df[risk_df['Risk Contribution (%)'] > 0.01]
                    risk_df = risk_df.sort_values('Risk Contribution (%)', ascending=True)
                    
                    fig_risk = px.bar(
                        risk_df,
                        x='Risk Contribution (%)',
                        y='Ticker',
                        orientation='h',
                        title="Risk Contribution by Stock",
                        labels={'Risk Contribution (%)': 'Risk Contribution (%)'}
                    )
                    fig_risk.update_layout(yaxis={'categoryorder': 'total ascending'})
                    st.plotly_chart(fig_risk, use_container_width=True)
                
                # Correlation heatmap
                st.subheader("🔗 Correlation Matrix")
                fig_corr = px.imshow(
                    correlation_matrix,
                    labels=dict(x="Stock", y="Stock", color="Correlation"),
                    x=correlation_matrix.index,
                    y=correlation_matrix.columns,
                    color_continuous_scale="RdBu",
                    aspect="auto"
                )
                st.plotly_chart(fig_corr, use_container_width=True)
            
            # Efficient Frontier
            if show_efficient_frontier:
                st.subheader("🎯 Efficient Frontier")
                st.markdown("**All optimal risk-return combinations**")
                
                with st.spinner("Computing efficient frontier..."):
                    frontier = compute_efficient_frontier(expected_returns, cov_matrix, n_points=50)
                    
                    if frontier:
                        frontier_df = pd.DataFrame(frontier)
                        
                        # Create efficient frontier plot
                        fig_frontier = go.Figure()
                        
                        # Plot efficient frontier
                        fig_frontier.add_trace(go.Scatter(
                            x=frontier_df['risk'] * 100,
                            y=frontier_df['return'] * 100,
                            mode='lines',
                            name='Efficient Frontier',
                            line=dict(color='blue', width=2)
                        ))
                        
                        # Plot individual stocks
                        individual_risks = np.sqrt(np.diag(cov_matrix)) * 100
                        fig_frontier.add_trace(go.Scatter(
                            x=individual_risks,
                            y=expected_returns * 100,
                            mode='markers+text',
                            name='Individual Stocks',
                            text=tickers,
                            textposition="top center",
                            marker=dict(size=10, color='red', symbol='diamond')
                        ))
                        
                        # Plot optimal portfolio
                        fig_frontier.add_trace(go.Scatter(
                            x=[result['std'] * 100],
                            y=[result['return'] * 100],
                            mode='markers',
                            name='Optimal Portfolio',
                            marker=dict(size=15, color='green', symbol='star')
                        ))
                        
                        fig_frontier.update_layout(
                            title="Efficient Frontier: Risk vs Return",
                            xaxis_title="Risk (Standard Deviation %)",
                            yaxis_title="Expected Return (%)",
                            hovermode='closest',
                            height=500
                        )
                        
                        st.plotly_chart(fig_frontier, use_container_width=True)
                        
                        st.caption("💡 The efficient frontier shows all optimal portfolios. Points above the frontier are unattainable, points below are suboptimal.")
            
            # Additional insights
            with st.expander("💡 Portfolio Insights"):
                st.markdown(f"""
                **Portfolio Summary:**
                - **Total Weight Allocated:** {optimal_weights.sum()*100:.2f}%
                - **Number of Positions:** {(optimal_weights > 0.01).sum()} out of {len(tickers)} stocks
                - **Largest Position:** {results_df_display.iloc[0]['Ticker']} ({results_df_display.iloc[0]['Weight (%)']:.2f}%)
                - **Diversification:** Portfolio risk ({result['std']*100:.2f}%) is {'lower' if result['std'] < np.sqrt(np.diag(cov_matrix)).mean() else 'higher'} than average individual stock risk
                
                **Optimization Details:**
                - Optimization method: scipy.optimize (SLSQP)
                - Constraint: Target return ≥ {target_return*100:.2f}%
                - Constraint: Fully invested (weights sum to 1)
                - Constraint: No short selling (weights ≥ 0)
                """)
            
        except Exception as e:
            st.error(f"Error: {str(e)}")
            st.exception(e)

else:
    # Initial state - show instructions
    st.info("👈 Configure your portfolio in the sidebar and click 'Optimize Portfolio' to begin.")
    
    st.markdown("""
    ### 📚 How to Use
    
    1. **Enter Stock Tickers**: Add stock symbols (e.g., AAPL, MSFT, GOOGL) in the sidebar
    2. **Set Date Range**: Choose the historical period for analysis
    3. **Choose Target Return**: Select your desired annual return percentage
    4. **Click Optimize**: The app will:
       - Fetch historical stock prices
       - Compute returns and covariance matrix
       - Solve the optimization problem
       - Display optimal portfolio weights and visualizations
    
    ### 🎯 What This App Does
    
    This app implements **prescriptive analytics** for portfolio optimization:
    
    - **Descriptive**: Analyzes historical stock data (returns, correlations)
    - **Prescriptive**: Solves the optimization problem to find optimal weights
    - **Communication**: Visualizes results with interactive charts
    
    The optimization minimizes portfolio risk (variance) while achieving your target return.
    """)

