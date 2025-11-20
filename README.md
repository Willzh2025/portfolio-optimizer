# 📊 Portfolio Optimizer

A Streamlit-based portfolio optimization application that uses prescriptive analytics to find optimal portfolio weights by minimizing risk while achieving target returns.

## 🎯 Features

- **Data Collection**: Fetches historical stock prices using yfinance API
- **Statistical Analysis**: Computes returns, covariance matrix, and correlations
- **Mathematical Optimization**: Solves quadratic programming problem to minimize portfolio variance
- **Prescriptive Recommendations**: Outputs optimal portfolio weights
- **Interactive Visualizations**:
  - Portfolio allocation pie chart
  - Efficient frontier plot
  - Risk contribution analysis
  - Correlation matrix heatmap
- **Dual Implementation**: Supports both scipy (free) and Gurobi (advanced features)

## 🏗️ Architecture

```
portfolio_optimizer/
├── app.py              # Streamlit interface
├── optimizer.py        # Gurobi version (optional)
├── optimizer_scipy.py  # scipy version (primary)
├── data.py             # Data fetching and statistics
└── requirements.txt    # Dependencies
```

## 📋 Prerequisites

- Python 3.8 or higher
- pip package manager

## 🚀 Installation

1. **Clone the repository** (or download the files):
   ```bash
   git clone <your-repo-url>
   cd portfoliocursor
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

   Note: Gurobi is optional and requires a license. The app works perfectly with scipy alone.

## 💻 Usage

1. **Run the Streamlit app**:
   ```bash
   streamlit run app.py
   ```

2. **Open your browser** to the URL shown (typically `http://localhost:8501`)

3. **Configure your portfolio**:
   - Enter stock tickers (one per line) in the sidebar
   - Set the date range for historical data
   - Choose your target annual return
   - Click "🚀 Optimize Portfolio"

4. **View results**:
   - Optimal portfolio weights
   - Risk-return metrics
   - Interactive visualizations
   - Efficient frontier

## 📊 Example

Input:
- Tickers: AAPL, MSFT, GOOGL, AMZN, TSLA
- Date Range: Last 2 years
- Target Return: 12%

Output:
- Optimal weights for each stock
- Portfolio expected return and risk
- Efficient frontier visualization
- Risk contribution analysis

## 🔬 Mathematical Formulation

The optimization problem solves:

**Minimize**: Portfolio Variance = w^T Σ w

**Subject to**:
- w^T μ ≥ r_target (achieve target return)
- Σ w_i = 1 (fully invested)
- w_i ≥ 0 (no short selling)

Where:
- w = portfolio weights
- Σ = covariance matrix
- μ = expected returns
- r_target = desired return

## 🛠️ Technologies Used

- **Streamlit**: Web application framework
- **yfinance**: Stock data API
- **scipy**: Optimization solver
- **numpy/pandas**: Data manipulation
- **plotly**: Interactive visualizations
- **Gurobi** (optional): Advanced optimization with cardinality constraints

## 📁 Project Structure

- `app.py`: Main Streamlit application with UI and visualizations
- `data.py`: Functions for fetching stock data and computing statistics
- `optimizer_scipy.py`: Portfolio optimization using scipy (primary)
- `optimizer.py`: Portfolio optimization using Gurobi (optional, for advanced features)
- `requirements.txt`: Python package dependencies

## 🌐 Deployment

### Streamlit Cloud (Recommended)

1. Push your code to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Sign in with GitHub
4. Click "New app"
5. Select your repository and branch
6. Set main file path to `app.py`
7. Deploy!

Your app will be live at: `yourname-portfolio.streamlit.app`

### Local Development

For local development with Gurobi (cardinality constraints):
1. Install Gurobi with academic or commercial license
2. Update `app.py` to use `optimizer.py` instead of `optimizer_scipy.py`

## 📝 License

This project is open source and available for educational purposes.

## 🤝 Contributing

Contributions, issues, and feature requests are welcome!

## 📧 Contact

For questions or suggestions, please open an issue on GitHub.

---

**Built with ❤️ using Streamlit and Prescriptive Analytics**

