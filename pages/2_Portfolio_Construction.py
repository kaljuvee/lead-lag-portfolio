import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import networkx as nx
from scipy.stats import pearsonr
from scipy.linalg import eig
from sklearn.cluster import KMeans
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Portfolio Construction",
    page_icon="🎯",
    layout="wide"
)

st.title("🎯 Portfolio Construction")
st.markdown("Build lead-lag portfolios using d-LE-SC clustering algorithm")
st.markdown("---")

# Check if data is available
if 'processed_data' not in st.session_state or st.session_state.processed_data is None:
    st.warning("⚠️ No processed data available. Please go to the Data Collection page first.")
    st.stop()

# Sidebar controls
st.sidebar.header("🎛️ Portfolio Parameters")

# Algorithm parameters
st.sidebar.subheader("🔧 d-LE-SC Parameters")
lookback_window = st.sidebar.slider("Lookback Window (days)", 20, 120, 60)
max_iterations = st.sidebar.slider("Max Iterations", 5, 20, 10)
eta_init = st.sidebar.slider("Initial η (noise parameter)", 0.1, 0.4, 0.25)

# Portfolio parameters
st.sidebar.subheader("📊 Portfolio Settings")
strategy_type = st.sidebar.selectbox(
    "Strategy Type",
    ["Overnight-Lead-Daytime", "Daytime-Lead-Overnight"]
)
top_leaders_pct = st.sidebar.slider("Top Leaders % to Use", 10, 100, 50)
portfolio_quantiles = st.sidebar.slider("Portfolio Quantiles (%)", 10, 50, 20)

# Stock selection
max_stocks = st.sidebar.slider("Maximum Stocks", 20, 100, 50)

# Get data
processed_data = st.session_state.processed_data
tickers = list(processed_data.keys())[:max_stocks]

class DLESCClustering:
    """d-LE-SC (directed Likelihood Estimation Spectral Clustering) Algorithm"""
    
    def __init__(self, max_iterations=10, eta_init=0.25):
        self.max_iterations = max_iterations
        self.eta_init = eta_init
        self.eta_history = []
        self.objective_history = []
    
    def calculate_lead_lag_matrix(self, data_dict, strategy_type, lookback_window):
        """Calculate lead-lag correlation matrix"""
        tickers = list(data_dict.keys())
        n_stocks = len(tickers)
        matrix = np.zeros((n_stocks, n_stocks))
        
        for i, ticker_i in enumerate(tickers):
            for j, ticker_j in enumerate(tickers):
                if i != j:
                    try:
                        data_i = data_dict[ticker_i].tail(lookback_window)
                        data_j = data_dict[ticker_j].tail(lookback_window)
                        
                        # Align dates
                        common_dates = data_i.index.intersection(data_j.index)
                        if len(common_dates) < 10:
                            continue
                        
                        data_i_aligned = data_i.loc[common_dates]
                        data_j_aligned = data_j.loc[common_dates]
                        
                        if strategy_type == "Overnight-Lead-Daytime":
                            # Overnight returns of i lead daytime returns of j
                            corr, _ = pearsonr(
                                data_i_aligned['overnight_return'].dropna(),
                                data_j_aligned['daytime_return'].dropna()
                            )
                        else:
                            # Daytime returns of i lead overnight returns of j
                            daytime_shifted = data_i_aligned['daytime_return'].shift(1).dropna()
                            overnight_aligned = data_j_aligned['overnight_return'].dropna()
                            
                            if len(daytime_shifted) > 0 and len(overnight_aligned) > 0:
                                min_len = min(len(daytime_shifted), len(overnight_aligned))
                                corr, _ = pearsonr(
                                    daytime_shifted.iloc[:min_len],
                                    overnight_aligned.iloc[:min_len]
                                )
                            else:
                                corr = 0
                        
                        matrix[i, j] = corr
                        
                    except Exception as e:
                        continue
        
        return matrix, tickers
    
    def calculate_flows(self, A, C_lead, C_lag):
        """Calculate net flow and total flow between clusters"""
        net_flow = 0
        total_flow = 0
        
        for i in C_lead:
            for j in C_lag:
                net_flow += A[i, j] - A[j, i]
                total_flow += A[i, j] + A[j, i]
        
        return net_flow, total_flow
    
    def update_eta(self, A, C_lead, C_lag):
        """Update eta parameter based on current clustering"""
        if len(C_lead) == 0 or len(C_lag) == 0:
            return self.eta_init
        
        # Calculate flows
        net_flow, total_flow = self.calculate_flows(A, C_lead, C_lag)
        
        if total_flow == 0:
            return self.eta_init
        
        # Calculate directional flows
        lead_to_lag_flow = sum(A[i, j] for i in C_lead for j in C_lag)
        lag_to_lead_flow = sum(A[j, i] for i in C_lead for j in C_lag)
        
        if total_flow > 0:
            eta_1 = lead_to_lag_flow / total_flow if total_flow > 0 else 0.5
            eta_2 = lag_to_lead_flow / total_flow if total_flow > 0 else 0.5
            eta_new = min(eta_1, eta_2)
            return max(0.01, min(0.49, eta_new))  # Keep eta in valid range
        
        return self.eta_init
    
    def fit(self, A):
        """Fit d-LE-SC clustering algorithm"""
        n = A.shape[0]
        eta = self.eta_init
        self.eta_history = [eta]
        self.objective_history = []
        
        # Take absolute values for adjacency matrix
        A_abs = np.abs(A)
        
        for iteration in range(self.max_iterations):
            try:
                # Construct Hermitian matrix H
                if eta <= 0 or eta >= 0.5:
                    eta = 0.25
                
                # Calculate coefficients
                coeff1 = np.log((1 - eta) / eta) if eta > 0 and eta < 1 else 1.0
                coeff2 = np.log(1 / (4 * eta * (1 - eta))) if eta > 0 and eta < 0.5 else 1.0
                
                # Build Hermitian matrix
                H = 1j * coeff1 * (A - A.T) + coeff2 * (A + A.T)
                
                # Compute eigenvalues and eigenvectors
                eigenvals, eigenvecs = eig(H)
                
                # Get top eigenvector
                top_idx = np.argmax(np.real(eigenvals))
                top_eigenvec = eigenvecs[:, top_idx]
                
                # Create embedding
                embedding = np.column_stack([np.real(top_eigenvec), np.imag(top_eigenvec)])
                
                # K-means clustering
                kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
                labels = kmeans.fit_predict(embedding)
                
                # Identify lead and lag clusters
                C_lead = np.where(labels == 0)[0]
                C_lag = np.where(labels == 1)[0]
                
                # Calculate objective (simplified)
                net_flow, total_flow = self.calculate_flows(A_abs, C_lead, C_lag)
                objective = coeff1 * net_flow + coeff2 * total_flow
                self.objective_history.append(objective)
                
                # Update eta
                eta_new = self.update_eta(A_abs, C_lead, C_lag)
                
                # Check convergence
                if abs(eta_new - eta) < 1e-4:
                    break
                
                eta = eta_new
                self.eta_history.append(eta)
                
            except Exception as e:
                st.warning(f"Iteration {iteration} failed: {str(e)}")
                break
        
        # Ensure we have valid clusters
        if len(C_lead) == 0 or len(C_lag) == 0:
            # Fallback: split randomly
            indices = np.arange(n)
            np.random.shuffle(indices)
            split_point = n // 2
            C_lead = indices[:split_point]
            C_lag = indices[split_point:]
        
        return C_lead, C_lag, labels

def calculate_portfolio_signals(data_dict, C_lead, C_lag, tickers, strategy_type, top_leaders_pct):
    """Calculate portfolio signals based on leader cluster"""
    
    # Get leader stocks data
    leader_tickers = [tickers[i] for i in C_lead]
    
    if len(leader_tickers) == 0:
        return None, None, None
    
    # Calculate lead scores for each leader stock
    lead_scores = {}
    latest_date = None
    
    for ticker in leader_tickers:
        try:
            data = data_dict[ticker]
            if latest_date is None:
                latest_date = data.index[-1]
            
            # Lead score is the sum of correlations to lagger stocks
            lead_score = 0
            for lag_idx in C_lag:
                lag_ticker = tickers[lag_idx]
                if lag_ticker in data_dict:
                    # Calculate recent correlation
                    leader_data = data.tail(30)
                    lagger_data = data_dict[lag_ticker].tail(30)
                    
                    common_dates = leader_data.index.intersection(lagger_data.index)
                    if len(common_dates) > 10:
                        leader_aligned = leader_data.loc[common_dates]
                        lagger_aligned = lagger_data.loc[common_dates]
                        
                        if strategy_type == "Overnight-Lead-Daytime":
                            corr, _ = pearsonr(
                                leader_aligned['overnight_return'].dropna(),
                                lagger_aligned['daytime_return'].dropna()
                            )
                        else:
                            corr, _ = pearsonr(
                                leader_aligned['daytime_return'].shift(1).dropna(),
                                lagger_aligned['overnight_return'].dropna()
                            )
                        
                        lead_score += abs(corr)
            
            lead_scores[ticker] = lead_score
            
        except Exception as e:
            continue
    
    # Select top leaders
    if not lead_scores:
        return None, None, None
    
    sorted_leaders = sorted(lead_scores.items(), key=lambda x: x[1], reverse=True)
    n_top_leaders = max(1, int(len(sorted_leaders) * top_leaders_pct / 100))
    top_leaders = [ticker for ticker, _ in sorted_leaders[:n_top_leaders]]
    
    # Calculate signal from top leaders
    signal_returns = []
    for ticker in top_leaders:
        try:
            data = data_dict[ticker]
            if strategy_type == "Overnight-Lead-Daytime":
                latest_return = data['overnight_return'].iloc[-1]
            else:
                latest_return = data['daytime_return'].iloc[-1]
            
            if not np.isnan(latest_return):
                signal_returns.append(latest_return)
        except:
            continue
    
    if signal_returns:
        signal = np.mean(signal_returns)
    else:
        signal = 0
    
    return signal, top_leaders, lead_scores

def construct_portfolio(data_dict, C_lag, tickers, signal, portfolio_quantiles):
    """Construct long-short portfolio from lagger stocks"""
    
    lagger_tickers = [tickers[i] for i in C_lag]
    
    if len(lagger_tickers) == 0 or signal == 0:
        return None, None, None
    
    # Calculate lag scores for each lagger stock
    lag_scores = {}
    
    for ticker in lagger_tickers:
        try:
            data = data_dict[ticker]
            # Lag score could be based on recent performance or correlation strength
            # For simplicity, use recent return momentum
            recent_returns = data['close_to_close_return'].tail(5).mean()
            lag_scores[ticker] = recent_returns
        except:
            continue
    
    if not lag_scores:
        return None, None, None
    
    # Sort laggers by lag score
    sorted_laggers = sorted(lag_scores.items(), key=lambda x: x[1])
    
    # Create quantiles
    n_stocks = len(sorted_laggers)
    quantile_size = max(1, int(n_stocks * portfolio_quantiles / 100))
    
    if signal > 0:
        # Positive signal: long top quantile, short bottom quantile
        long_stocks = [ticker for ticker, _ in sorted_laggers[-quantile_size:]]
        short_stocks = [ticker for ticker, _ in sorted_laggers[:quantile_size]]
    else:
        # Negative signal: long bottom quantile, short top quantile
        long_stocks = [ticker for ticker, _ in sorted_laggers[:quantile_size]]
        short_stocks = [ticker for ticker, _ in sorted_laggers[-quantile_size:]]
    
    return long_stocks, short_stocks, lag_scores

# Main analysis
st.header("🔧 d-LE-SC Clustering Algorithm")

# Initialize clustering
clustering = DLESCClustering(max_iterations=max_iterations, eta_init=eta_init)

# Calculate lead-lag matrix
with st.spinner("Calculating lead-lag correlation matrix..."):
    lead_lag_matrix, ticker_list = clustering.calculate_lead_lag_matrix(
        {k: v for k, v in processed_data.items() if k in tickers},
        strategy_type,
        lookback_window
    )

# Display matrix
st.subheader("📊 Lead-Lag Correlation Matrix")
fig_matrix = px.imshow(
    lead_lag_matrix,
    x=ticker_list,
    y=ticker_list,
    color_continuous_scale="RdBu_r",
    aspect="auto",
    title=f"{strategy_type} Correlation Matrix",
    color_continuous_midpoint=0
)
fig_matrix.update_layout(height=500)
st.plotly_chart(fig_matrix, use_container_width=True)

# Run clustering
if st.button("🎯 Run d-LE-SC Clustering", type="primary"):
    with st.spinner("Running d-LE-SC clustering algorithm..."):
        C_lead, C_lag, labels = clustering.fit(lead_lag_matrix)
        
        # Store results in session state
        st.session_state.clustering_results = {
            'C_lead': C_lead,
            'C_lag': C_lag,
            'labels': labels,
            'ticker_list': ticker_list,
            'lead_lag_matrix': lead_lag_matrix,
            'eta_history': clustering.eta_history,
            'objective_history': clustering.objective_history
        }

# Display clustering results
if 'clustering_results' in st.session_state:
    results = st.session_state.clustering_results
    C_lead = results['C_lead']
    C_lag = results['C_lag']
    labels = results['labels']
    ticker_list = results['ticker_list']
    
    st.success(f"✅ Clustering completed! Found {len(C_lead)} leaders and {len(C_lag)} laggers")
    
    # Display clusters
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🎯 Leader Stocks")
        leader_stocks = [ticker_list[i] for i in C_lead]
        st.write(leader_stocks)
        
        if len(leader_stocks) > 0:
            # Show leader characteristics
            leader_data = []
            for ticker in leader_stocks:
                if ticker in processed_data:
                    data = processed_data[ticker]
                    recent_return = data['overnight_return'].tail(10).mean() if strategy_type == "Overnight-Lead-Daytime" else data['daytime_return'].tail(10).mean()
                    volatility = data['close_to_close_return'].tail(30).std()
                    leader_data.append({
                        'Stock': ticker,
                        'Avg Recent Return': recent_return,
                        'Volatility': volatility
                    })
            
            if leader_data:
                leader_df = pd.DataFrame(leader_data)
                st.dataframe(leader_df.round(4))
    
    with col2:
        st.subheader("🎯 Lagger Stocks")
        lagger_stocks = [ticker_list[i] for i in C_lag]
        st.write(lagger_stocks)
        
        if len(lagger_stocks) > 0:
            # Show lagger characteristics
            lagger_data = []
            for ticker in lagger_stocks:
                if ticker in processed_data:
                    data = processed_data[ticker]
                    recent_return = data['daytime_return'].tail(10).mean() if strategy_type == "Overnight-Lead-Daytime" else data['overnight_return'].tail(10).mean()
                    volatility = data['close_to_close_return'].tail(30).std()
                    lagger_data.append({
                        'Stock': ticker,
                        'Avg Recent Return': recent_return,
                        'Volatility': volatility
                    })
            
            if lagger_data:
                lagger_df = pd.DataFrame(lagger_data)
                st.dataframe(lagger_df.round(4))
    
    # Clustering visualization
    st.subheader("🎨 Clustering Visualization")
    
    # Create clustered heatmap
    clustered_matrix = lead_lag_matrix.copy()
    clustered_tickers = [ticker_list[i] for i in C_lead] + [ticker_list[i] for i in C_lag]
    
    # Reorder matrix
    reorder_indices = list(C_lead) + list(C_lag)
    clustered_matrix = clustered_matrix[np.ix_(reorder_indices, reorder_indices)]
    
    fig_clustered = px.imshow(
        clustered_matrix,
        x=clustered_tickers,
        y=clustered_tickers,
        color_continuous_scale="RdBu_r",
        aspect="auto",
        title="Clustered Lead-Lag Matrix (Leaders first, then Laggers)",
        color_continuous_midpoint=0
    )
    
    # Add cluster separation line
    separation_line = len(C_lead) - 0.5
    fig_clustered.add_hline(y=separation_line, line_dash="dash", line_color="black", line_width=2)
    fig_clustered.add_vline(x=separation_line, line_dash="dash", line_color="black", line_width=2)
    
    fig_clustered.update_layout(height=500)
    st.plotly_chart(fig_clustered, use_container_width=True)
    
    # Algorithm convergence
    st.subheader("📈 Algorithm Convergence")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Eta history
        fig_eta = go.Figure()
        fig_eta.add_trace(go.Scatter(
            x=list(range(len(results['eta_history']))),
            y=results['eta_history'],
            mode='lines+markers',
            name='η parameter'
        ))
        fig_eta.update_layout(
            title="η Parameter Evolution",
            xaxis_title="Iteration",
            yaxis_title="η value",
            height=300
        )
        st.plotly_chart(fig_eta, use_container_width=True)
    
    with col2:
        # Objective history
        if results['objective_history']:
            fig_obj = go.Figure()
            fig_obj.add_trace(go.Scatter(
                x=list(range(len(results['objective_history']))),
                y=results['objective_history'],
                mode='lines+markers',
                name='Objective'
            ))
            fig_obj.update_layout(
                title="Objective Function",
                xaxis_title="Iteration",
                yaxis_title="Objective Value",
                height=300
            )
            st.plotly_chart(fig_obj, use_container_width=True)
    
    # Portfolio construction
    st.header("📊 Portfolio Construction")
    
    if st.button("🚀 Generate Portfolio Signals", type="primary"):
        with st.spinner("Calculating portfolio signals..."):
            # Calculate signals
            signal, top_leaders, lead_scores = calculate_portfolio_signals(
                processed_data, C_lead, C_lag, ticker_list, strategy_type, top_leaders_pct
            )
            
            if signal is not None:
                # Construct portfolio
                long_stocks, short_stocks, lag_scores = construct_portfolio(
                    processed_data, C_lag, ticker_list, signal, portfolio_quantiles
                )
                
                # Store portfolio results
                st.session_state.portfolio_results = {
                    'signal': signal,
                    'top_leaders': top_leaders,
                    'lead_scores': lead_scores,
                    'long_stocks': long_stocks,
                    'short_stocks': short_stocks,
                    'lag_scores': lag_scores
                }
                
                st.success(f"✅ Portfolio signals generated! Signal: {signal:.4f}")
            else:
                st.error("❌ Failed to generate portfolio signals")

# Display portfolio results
if 'portfolio_results' in st.session_state:
    portfolio = st.session_state.portfolio_results
    
    st.subheader("📊 Portfolio Composition")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Portfolio Signal", f"{portfolio['signal']:.4f}")
        signal_direction = "📈 Bullish" if portfolio['signal'] > 0 else "📉 Bearish"
        st.write(signal_direction)
    
    with col2:
        st.metric("Long Positions", len(portfolio['long_stocks']) if portfolio['long_stocks'] else 0)
    
    with col3:
        st.metric("Short Positions", len(portfolio['short_stocks']) if portfolio['short_stocks'] else 0)
    
    # Portfolio details
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📈 Long Positions")
        if portfolio['long_stocks']:
            long_df = pd.DataFrame({
                'Stock': portfolio['long_stocks'],
                'Position': ['Long'] * len(portfolio['long_stocks'])
            })
            st.dataframe(long_df)
        else:
            st.write("No long positions")
    
    with col2:
        st.subheader("📉 Short Positions")
        if portfolio['short_stocks']:
            short_df = pd.DataFrame({
                'Stock': portfolio['short_stocks'],
                'Position': ['Short'] * len(portfolio['short_stocks'])
            })
            st.dataframe(short_df)
        else:
            st.write("No short positions")
    
    # Top leaders contributing to signal
    st.subheader("🎯 Top Leaders (Signal Contributors)")
    if portfolio['top_leaders']:
        leaders_df = pd.DataFrame([
            {'Stock': ticker, 'Lead Score': portfolio['lead_scores'].get(ticker, 0)}
            for ticker in portfolio['top_leaders']
        ])
        st.dataframe(leaders_df.round(4))

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666;'>
    <p>💡 The d-LE-SC algorithm identifies leader and lagger groups to construct cross-stock portfolios</p>
</div>
""", unsafe_allow_html=True)

