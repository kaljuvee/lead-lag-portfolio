import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Performance Evaluation",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Performance Evaluation")
st.markdown("Backtest strategies and evaluate risk-adjusted returns")
st.markdown("---")

# Check if data is available
if 'processed_data' not in st.session_state or st.session_state.processed_data is None:
    st.warning("⚠️ No processed data available. Please go to the Data Collection page first.")
    st.stop()

# Sidebar controls
st.sidebar.header("🎛️ Backtesting Parameters")

# Backtesting parameters
st.sidebar.subheader("📊 Strategy Settings")
strategy_type = st.sidebar.selectbox(
    "Strategy Type",
    ["Overnight-Lead-Daytime", "Daytime-Lead-Overnight", "Both"]
)

rebalance_freq = st.sidebar.selectbox(
    "Rebalancing Frequency",
    ["Daily", "Weekly", "Monthly"]
)

lookback_window = st.sidebar.slider("Lookback Window (days)", 20, 120, 60)
transaction_cost = st.sidebar.slider("Transaction Cost (bps)", 0, 50, 10) / 10000

# Portfolio parameters
st.sidebar.subheader("📈 Portfolio Settings")
max_stocks = st.sidebar.slider("Maximum Stocks", 20, 100, 50)
portfolio_quantiles = st.sidebar.slider("Portfolio Quantiles (%)", 10, 50, 20)
max_weight = st.sidebar.slider("Maximum Weight per Stock (%)", 5, 20, 10) / 100

# Risk management
st.sidebar.subheader("⚠️ Risk Management")
max_leverage = st.sidebar.slider("Maximum Leverage", 1.0, 3.0, 2.0)
stop_loss = st.sidebar.slider("Stop Loss (%)", 0, 20, 10) / 100

# Get data
processed_data = st.session_state.processed_data
tickers = list(processed_data.keys())[:max_stocks]

class PerformanceEvaluator:
    """Performance evaluation and backtesting framework"""
    
    def __init__(self, data_dict, transaction_cost=0.001):
        self.data_dict = data_dict
        self.transaction_cost = transaction_cost
        self.results = {}
    
    def calculate_simple_strategy_returns(self, strategy_type, lookback_window):
        """Calculate returns for a simple lead-lag strategy"""
        
        # Get aligned data for all stocks
        all_data = {}
        common_dates = None
        
        for ticker in self.data_dict.keys():
            data = self.data_dict[ticker]
            if common_dates is None:
                common_dates = data.index
            else:
                common_dates = common_dates.intersection(data.index)
            all_data[ticker] = data
        
        if len(common_dates) < lookback_window:
            return None
        
        # Sort dates
        common_dates = sorted(common_dates)
        
        # Calculate strategy returns
        portfolio_returns = []
        dates = []
        positions = []
        
        for i in range(lookback_window, len(common_dates)):
            current_date = common_dates[i]
            lookback_start = common_dates[i - lookback_window]
            
            try:
                # Calculate correlations for the lookback period
                correlations = {}
                
                for ticker1 in all_data.keys():
                    for ticker2 in all_data.keys():
                        if ticker1 != ticker2:
                            data1 = all_data[ticker1].loc[lookback_start:current_date]
                            data2 = all_data[ticker2].loc[lookback_start:current_date]
                            
                            if len(data1) > 10 and len(data2) > 10:
                                if strategy_type == "Overnight-Lead-Daytime":
                                    corr = data1['overnight_return'].corr(data2['daytime_return'])
                                else:
                                    corr = data1['daytime_return'].shift(1).corr(data2['overnight_return'])
                                
                                if not np.isnan(corr):
                                    correlations[(ticker1, ticker2)] = corr
                
                if not correlations:
                    continue
                
                # Simple strategy: go long stocks with strong positive lead-lag relationships
                # and short stocks with strong negative relationships
                
                stock_scores = {}
                for ticker in all_data.keys():
                    score = 0
                    count = 0
                    
                    # Score based on how much this stock leads others
                    for (t1, t2), corr in correlations.items():
                        if t1 == ticker:
                            score += corr
                            count += 1
                    
                    if count > 0:
                        stock_scores[ticker] = score / count
                
                if not stock_scores:
                    continue
                
                # Create portfolio
                sorted_stocks = sorted(stock_scores.items(), key=lambda x: x[1])
                n_stocks = len(sorted_stocks)
                quantile_size = max(1, int(n_stocks * portfolio_quantiles / 100))
                
                long_stocks = [ticker for ticker, _ in sorted_stocks[-quantile_size:]]
                short_stocks = [ticker for ticker, _ in sorted_stocks[:quantile_size]]
                
                # Calculate portfolio return for next period
                portfolio_return = 0
                position_count = 0
                
                # Long positions
                for ticker in long_stocks:
                    if current_date in all_data[ticker].index:
                        if strategy_type == "Overnight-Lead-Daytime":
                            ret = all_data[ticker].loc[current_date, 'daytime_return']
                        else:
                            ret = all_data[ticker].loc[current_date, 'overnight_return']
                        
                        if not np.isnan(ret):
                            portfolio_return += ret / (len(long_stocks) + len(short_stocks))
                            position_count += 1
                
                # Short positions
                for ticker in short_stocks:
                    if current_date in all_data[ticker].index:
                        if strategy_type == "Overnight-Lead-Daytime":
                            ret = all_data[ticker].loc[current_date, 'daytime_return']
                        else:
                            ret = all_data[ticker].loc[current_date, 'overnight_return']
                        
                        if not np.isnan(ret):
                            portfolio_return -= ret / (len(long_stocks) + len(short_stocks))
                            position_count += 1
                
                # Apply transaction costs
                portfolio_return -= self.transaction_cost * position_count
                
                portfolio_returns.append(portfolio_return)
                dates.append(current_date)
                positions.append({
                    'long': long_stocks,
                    'short': short_stocks,
                    'n_positions': position_count
                })
                
            except Exception as e:
                continue
        
        if not portfolio_returns:
            return None
        
        return pd.Series(portfolio_returns, index=dates), positions
    
    def calculate_performance_metrics(self, returns):
        """Calculate comprehensive performance metrics"""
        if returns is None or len(returns) == 0:
            return {}
        
        # Basic statistics
        total_return = (1 + returns).prod() - 1
        annualized_return = (1 + returns.mean()) ** 252 - 1
        volatility = returns.std() * np.sqrt(252)
        
        # Sharpe ratio
        sharpe_ratio = annualized_return / volatility if volatility > 0 else 0
        
        # Hit rate
        hit_rate = (returns > 0).mean()
        
        # Maximum drawdown and Calmar ratio
        cumulative = (1 + returns).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        max_drawdown = drawdown.min()
        calmar_ratio = annualized_return / abs(max_drawdown) if max_drawdown != 0 else 0
        
        # Additional metrics
        skewness = returns.skew()
        kurtosis = returns.kurtosis()
        
        # VaR and CVaR
        var_95 = returns.quantile(0.05)
        cvar_95 = returns[returns <= var_95].mean()
        
        return {
            'Total Return': total_return,
            'Annualized Return': annualized_return,
            'Volatility': volatility,
            'Sharpe Ratio': sharpe_ratio,
            'Hit Rate': hit_rate,
            'Maximum Drawdown': max_drawdown,
            'Calmar Ratio': calmar_ratio,
            'Skewness': skewness,
            'Kurtosis': kurtosis,
            'VaR (95%)': var_95,
            'CVaR (95%)': cvar_95
        }
    
    def run_backtest(self, strategy_types, lookback_window):
        """Run comprehensive backtest"""
        results = {}
        
        for strategy in strategy_types:
            st.write(f"Running backtest for {strategy}...")
            returns, positions = self.calculate_simple_strategy_returns(strategy, lookback_window)
            
            if returns is not None:
                metrics = self.calculate_performance_metrics(returns)
                results[strategy] = {
                    'returns': returns,
                    'positions': positions,
                    'metrics': metrics
                }
        
        return results

# Initialize evaluator
evaluator = PerformanceEvaluator(
    {k: v for k, v in processed_data.items() if k in tickers},
    transaction_cost
)

# Run backtest
if st.button("🚀 Run Backtest", type="primary"):
    with st.spinner("Running comprehensive backtest..."):
        
        if strategy_type == "Both":
            strategies = ["Overnight-Lead-Daytime", "Daytime-Lead-Overnight"]
        else:
            strategies = [strategy_type]
        
        results = evaluator.run_backtest(strategies, lookback_window)
        st.session_state.backtest_results = results
        
        if results:
            st.success(f"✅ Backtest completed for {len(results)} strategies!")
        else:
            st.error("❌ Backtest failed - insufficient data or errors in calculation")

# Display results
if 'backtest_results' in st.session_state and st.session_state.backtest_results:
    results = st.session_state.backtest_results
    
    st.header("📊 Performance Summary")
    
    # Performance metrics table
    metrics_data = []
    for strategy_name, strategy_results in results.items():
        metrics = strategy_results['metrics']
        metrics_data.append({
            'Strategy': strategy_name,
            **{k: v for k, v in metrics.items()}
        })
    
    if metrics_data:
        metrics_df = pd.DataFrame(metrics_data)
        
        # Format the dataframe for display
        display_df = metrics_df.copy()
        for col in display_df.columns:
            if col != 'Strategy':
                if 'Return' in col or 'Volatility' in col or 'Drawdown' in col or 'VaR' in col or 'CVaR' in col:
                    display_df[col] = display_df[col].apply(lambda x: f"{x:.2%}")
                elif 'Ratio' in col or 'Rate' in col:
                    display_df[col] = display_df[col].apply(lambda x: f"{x:.3f}")
                else:
                    display_df[col] = display_df[col].apply(lambda x: f"{x:.3f}")
        
        st.dataframe(display_df, use_container_width=True)
        
        # Key metrics highlights
        st.subheader("🎯 Key Performance Highlights")
        
        if len(results) == 1:
            strategy_name = list(results.keys())[0]
            metrics = results[strategy_name]['metrics']
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Annualized Return", f"{metrics['Annualized Return']:.2%}")
            with col2:
                st.metric("Sharpe Ratio", f"{metrics['Sharpe Ratio']:.3f}")
            with col3:
                st.metric("Hit Rate", f"{metrics['Hit Rate']:.1%}")
            with col4:
                st.metric("Max Drawdown", f"{metrics['Maximum Drawdown']:.2%}")
        
        else:
            # Compare strategies
            for strategy_name, strategy_results in results.items():
                metrics = strategy_results['metrics']
                st.subheader(f"📈 {strategy_name}")
                
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("Annualized Return", f"{metrics['Annualized Return']:.2%}")
                with col2:
                    st.metric("Sharpe Ratio", f"{metrics['Sharpe Ratio']:.3f}")
                with col3:
                    st.metric("Hit Rate", f"{metrics['Hit Rate']:.1%}")
                with col4:
                    st.metric("Max Drawdown", f"{metrics['Maximum Drawdown']:.2%}")
    
    # Performance charts
    st.header("📈 Performance Charts")
    
    # Cumulative returns
    st.subheader("💰 Cumulative Returns")
    
    fig_cumulative = go.Figure()
    
    for strategy_name, strategy_results in results.items():
        returns = strategy_results['returns']
        cumulative_returns = (1 + returns).cumprod()
        
        fig_cumulative.add_trace(go.Scatter(
            x=cumulative_returns.index,
            y=cumulative_returns.values,
            mode='lines',
            name=strategy_name,
            line=dict(width=2)
        ))
    
    fig_cumulative.update_layout(
        title="Cumulative Returns Comparison",
        xaxis_title="Date",
        yaxis_title="Cumulative Return",
        hovermode='x unified',
        height=500
    )
    
    st.plotly_chart(fig_cumulative, use_container_width=True)
    
    # Drawdown chart
    st.subheader("📉 Drawdown Analysis")
    
    fig_drawdown = go.Figure()
    
    for strategy_name, strategy_results in results.items():
        returns = strategy_results['returns']
        cumulative = (1 + returns).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        
        fig_drawdown.add_trace(go.Scatter(
            x=drawdown.index,
            y=drawdown.values,
            mode='lines',
            name=strategy_name,
            fill='tonexty' if strategy_name == list(results.keys())[0] else None,
            line=dict(width=2)
        ))
    
    fig_drawdown.update_layout(
        title="Drawdown Analysis",
        xaxis_title="Date",
        yaxis_title="Drawdown",
        hovermode='x unified',
        height=400
    )
    
    st.plotly_chart(fig_drawdown, use_container_width=True)
    
    # Rolling performance
    st.subheader("📊 Rolling Performance Metrics")
    
    rolling_window = st.selectbox("Rolling Window", [30, 60, 90, 180], index=1)
    
    fig_rolling = make_subplots(
        rows=2, cols=2,
        subplot_titles=("Rolling Sharpe Ratio", "Rolling Volatility", "Rolling Hit Rate", "Rolling Returns"),
        vertical_spacing=0.1
    )
    
    for strategy_name, strategy_results in results.items():
        returns = strategy_results['returns']
        
        # Rolling Sharpe
        rolling_sharpe = returns.rolling(rolling_window).mean() / returns.rolling(rolling_window).std() * np.sqrt(252)
        fig_rolling.add_trace(
            go.Scatter(x=rolling_sharpe.index, y=rolling_sharpe.values, name=f"{strategy_name} Sharpe", line=dict(width=1)),
            row=1, col=1
        )
        
        # Rolling Volatility
        rolling_vol = returns.rolling(rolling_window).std() * np.sqrt(252)
        fig_rolling.add_trace(
            go.Scatter(x=rolling_vol.index, y=rolling_vol.values, name=f"{strategy_name} Vol", line=dict(width=1)),
            row=1, col=2
        )
        
        # Rolling Hit Rate
        rolling_hit = returns.rolling(rolling_window).apply(lambda x: (x > 0).mean())
        fig_rolling.add_trace(
            go.Scatter(x=rolling_hit.index, y=rolling_hit.values, name=f"{strategy_name} Hit Rate", line=dict(width=1)),
            row=2, col=1
        )
        
        # Rolling Returns
        rolling_ret = returns.rolling(rolling_window).mean() * 252
        fig_rolling.add_trace(
            go.Scatter(x=rolling_ret.index, y=rolling_ret.values, name=f"{strategy_name} Returns", line=dict(width=1)),
            row=2, col=2
        )
    
    fig_rolling.update_layout(height=600, showlegend=False)
    st.plotly_chart(fig_rolling, use_container_width=True)
    
    # Return distribution
    st.subheader("📊 Return Distribution Analysis")
    
    fig_dist = go.Figure()
    
    for strategy_name, strategy_results in results.items():
        returns = strategy_results['returns']
        
        fig_dist.add_trace(go.Histogram(
            x=returns.values,
            name=strategy_name,
            opacity=0.7,
            nbinsx=50
        ))
    
    fig_dist.update_layout(
        title="Daily Returns Distribution",
        xaxis_title="Daily Return",
        yaxis_title="Frequency",
        barmode='overlay',
        height=400
    )
    
    st.plotly_chart(fig_dist, use_container_width=True)
    
    # Risk-Return scatter
    if len(results) > 1:
        st.subheader("⚖️ Risk-Return Analysis")
        
        risk_return_data = []
        for strategy_name, strategy_results in results.items():
            metrics = strategy_results['metrics']
            risk_return_data.append({
                'Strategy': strategy_name,
                'Return': metrics['Annualized Return'],
                'Risk': metrics['Volatility'],
                'Sharpe': metrics['Sharpe Ratio']
            })
        
        risk_return_df = pd.DataFrame(risk_return_data)
        
        fig_risk_return = px.scatter(
            risk_return_df,
            x='Risk',
            y='Return',
            color='Sharpe',
            size='Sharpe',
            text='Strategy',
            title="Risk-Return Profile",
            labels={'Risk': 'Volatility (Annualized)', 'Return': 'Return (Annualized)'}
        )
        
        fig_risk_return.update_traces(textposition="top center")
        fig_risk_return.update_layout(height=400)
        
        st.plotly_chart(fig_risk_return, use_container_width=True)
    
    # Export results
    st.header("💾 Export Results")
    
    if st.button("📥 Download Performance Report"):
        # Create comprehensive report
        report_data = []
        
        for strategy_name, strategy_results in results.items():
            returns = strategy_results['returns']
            metrics = strategy_results['metrics']
            
            # Add daily returns
            for date, ret in returns.items():
                report_data.append({
                    'Date': date,
                    'Strategy': strategy_name,
                    'Daily_Return': ret,
                    'Cumulative_Return': (1 + returns.loc[:date]).prod() - 1
                })
        
        report_df = pd.DataFrame(report_data)
        csv = report_df.to_csv(index=False)
        
        st.download_button(
            label="📥 Download CSV",
            data=csv,
            file_name=f"performance_report_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv"
        )

else:
    st.info("👆 Configure your parameters and click 'Run Backtest' to start the performance evaluation!")
    
    # Show what the analysis will include
    st.header("📖 What You'll Get")
    
    st.markdown("""
    The performance evaluation will provide:
    
    ### 📊 Comprehensive Metrics
    - **Annualized Return**: Total return scaled to annual basis
    - **Sharpe Ratio**: Risk-adjusted return measure
    - **Hit Rate**: Percentage of profitable trading days
    - **Calmar Ratio**: Return relative to maximum drawdown
    - **Maximum Drawdown**: Largest peak-to-trough decline
    
    ### 📈 Visual Analysis
    - **Cumulative Returns**: Strategy performance over time
    - **Drawdown Charts**: Risk visualization
    - **Rolling Metrics**: Time-varying performance
    - **Return Distributions**: Statistical properties
    
    ### ⚖️ Risk Analysis
    - **Value at Risk (VaR)**: Potential losses at 95% confidence
    - **Conditional VaR**: Expected loss beyond VaR
    - **Volatility Analysis**: Return stability measures
    - **Risk-Return Profiles**: Efficiency comparison
    """)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666;'>
    <p>💡 The research shows overnight-lead-daytime strategies achieve 32.11% annual returns with 2.37 Sharpe ratio</p>
</div>
""", unsafe_allow_html=True)

