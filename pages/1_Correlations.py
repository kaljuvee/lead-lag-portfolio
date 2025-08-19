import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import plotly.figure_factory as ff
from plotly.subplots import make_subplots
import networkx as nx
from scipy.stats import pearsonr
import seaborn as sns

# Page configuration
st.set_page_config(
    page_title="Correlation Analysis",
    page_icon="🔗",
    layout="wide"
)

st.title("🔗 Correlation Analysis")
st.markdown("Explore overnight-daytime correlation networks and lead-lag relationships")
st.markdown("---")

# Check if data is available
if 'processed_data' not in st.session_state or st.session_state.processed_data is None:
    st.warning("⚠️ No processed data available. Please go to the Data Collection page first.")
    st.stop()

# Sidebar controls
st.sidebar.header("🎛️ Analysis Controls")

# Correlation parameters
st.sidebar.subheader("📊 Correlation Parameters")
lookback_window = st.sidebar.slider("Lookback Window (days)", 20, 120, 60)
min_correlation = st.sidebar.slider("Minimum Correlation Threshold", 0.0, 0.5, 0.1)
correlation_type = st.sidebar.selectbox(
    "Correlation Type",
    ["Overnight-Lead-Daytime", "Daytime-Lead-Overnight", "Both"]
)

# Network visualization parameters
st.sidebar.subheader("🌐 Network Visualization")
max_nodes = st.sidebar.slider("Maximum Nodes to Display", 20, 100, 50)
edge_threshold = st.sidebar.slider("Edge Correlation Threshold", 0.1, 0.8, 0.3)
layout_type = st.sidebar.selectbox("Network Layout", ["spring", "circular", "kamada_kawai"])

# Get data
processed_data = st.session_state.processed_data
tickers = list(processed_data.keys())[:max_nodes]  # Limit for performance

def calculate_correlation_matrix(data_dict, correlation_type, lookback_window):
    """Calculate correlation matrices for lead-lag relationships"""
    tickers = list(data_dict.keys())
    n_stocks = len(tickers)
    
    # Initialize matrices
    overnight_lead_daytime = np.zeros((n_stocks, n_stocks))
    daytime_lead_overnight = np.zeros((n_stocks, n_stocks))
    
    for i, ticker_i in enumerate(tickers):
        for j, ticker_j in enumerate(tickers):
            if i != j:  # Skip self-correlation
                try:
                    data_i = data_dict[ticker_i].tail(lookback_window)
                    data_j = data_dict[ticker_j].tail(lookback_window)
                    
                    # Align dates
                    common_dates = data_i.index.intersection(data_j.index)
                    if len(common_dates) < 10:  # Minimum data points
                        continue
                    
                    data_i_aligned = data_i.loc[common_dates]
                    data_j_aligned = data_j.loc[common_dates]
                    
                    # Overnight-lead-daytime correlation
                    if correlation_type in ["Overnight-Lead-Daytime", "Both"]:
                        corr_overnight_day, _ = pearsonr(
                            data_i_aligned['overnight_return'].dropna(),
                            data_j_aligned['daytime_return'].dropna()
                        )
                        overnight_lead_daytime[i, j] = corr_overnight_day
                    
                    # Daytime-lead-overnight correlation
                    if correlation_type in ["Daytime-Lead-Overnight", "Both"]:
                        # Shift daytime returns by 1 day to lead overnight
                        daytime_shifted = data_i_aligned['daytime_return'].shift(1).dropna()
                        overnight_aligned = data_j_aligned['overnight_return'].dropna()
                        
                        if len(daytime_shifted) > 0 and len(overnight_aligned) > 0:
                            min_len = min(len(daytime_shifted), len(overnight_aligned))
                            corr_day_overnight, _ = pearsonr(
                                daytime_shifted.iloc[:min_len],
                                overnight_aligned.iloc[:min_len]
                            )
                            daytime_lead_overnight[i, j] = corr_day_overnight
                
                except Exception as e:
                    continue
    
    return overnight_lead_daytime, daytime_lead_overnight, tickers

# Calculate correlations
with st.spinner("Calculating correlation matrices..."):
    overnight_lead_matrix, daytime_lead_matrix, ticker_list = calculate_correlation_matrix(
        {k: v for k, v in processed_data.items() if k in tickers},
        correlation_type,
        lookback_window
    )

# Main analysis tabs
tab1, tab2, tab3, tab4 = st.tabs(["📊 Correlation Heatmaps", "🌐 Network Analysis", "📈 Lead-Lag Patterns", "🔍 Stock Pair Analysis"])

with tab1:
    st.header("📊 Correlation Heatmaps")
    
    if correlation_type in ["Overnight-Lead-Daytime", "Both"]:
        st.subheader("🌙➡️☀️ Overnight-Lead-Daytime Correlations")
        
        # Create heatmap
        fig_heatmap1 = px.imshow(
            overnight_lead_matrix,
            x=ticker_list,
            y=ticker_list,
            color_continuous_scale="RdBu_r",
            aspect="auto",
            title="Overnight Returns (rows) vs Daytime Returns (columns)",
            color_continuous_midpoint=0
        )
        
        fig_heatmap1.update_layout(
            height=600,
            xaxis_title="Daytime Returns (Laggers)",
            yaxis_title="Overnight Returns (Leaders)"
        )
        
        st.plotly_chart(fig_heatmap1, use_container_width=True)
        
        # Summary statistics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Mean Correlation", f"{np.mean(overnight_lead_matrix[overnight_lead_matrix != 0]):.4f}")
        with col2:
            st.metric("Max Correlation", f"{np.max(overnight_lead_matrix):.4f}")
        with col3:
            st.metric("Min Correlation", f"{np.min(overnight_lead_matrix):.4f}")
        with col4:
            strong_correlations = np.sum(np.abs(overnight_lead_matrix) > edge_threshold)
            st.metric("Strong Correlations", strong_correlations)
    
    if correlation_type in ["Daytime-Lead-Overnight", "Both"]:
        st.subheader("☀️➡️🌙 Daytime-Lead-Overnight Correlations")
        
        # Create heatmap
        fig_heatmap2 = px.imshow(
            daytime_lead_matrix,
            x=ticker_list,
            y=ticker_list,
            color_continuous_scale="RdBu_r",
            aspect="auto",
            title="Daytime Returns (rows) vs Next Overnight Returns (columns)",
            color_continuous_midpoint=0
        )
        
        fig_heatmap2.update_layout(
            height=600,
            xaxis_title="Overnight Returns (Laggers)",
            yaxis_title="Daytime Returns (Leaders)"
        )
        
        st.plotly_chart(fig_heatmap2, use_container_width=True)

with tab2:
    st.header("🌐 Network Analysis")
    
    # Choose which matrix to visualize
    if correlation_type == "Both":
        network_type = st.selectbox("Select Network Type", ["Overnight-Lead-Daytime", "Daytime-Lead-Overnight"])
        matrix_to_use = overnight_lead_matrix if network_type == "Overnight-Lead-Daytime" else daytime_lead_matrix
    elif correlation_type == "Overnight-Lead-Daytime":
        matrix_to_use = overnight_lead_matrix
        network_type = "Overnight-Lead-Daytime"
    else:
        matrix_to_use = daytime_lead_matrix
        network_type = "Daytime-Lead-Overnight"
    
    # Create network graph
    G = nx.DiGraph()
    
    # Add nodes
    for i, ticker in enumerate(ticker_list):
        G.add_node(ticker)
    
    # Add edges based on correlation threshold
    edges_added = 0
    for i in range(len(ticker_list)):
        for j in range(len(ticker_list)):
            if i != j and abs(matrix_to_use[i, j]) > edge_threshold:
                G.add_edge(ticker_list[i], ticker_list[j], weight=matrix_to_use[i, j])
                edges_added += 1
    
    st.info(f"Network contains {G.number_of_nodes()} nodes and {G.number_of_edges()} edges")
    
    if G.number_of_edges() > 0:
        # Calculate layout
        if layout_type == "spring":
            pos = nx.spring_layout(G, k=1, iterations=50)
        elif layout_type == "circular":
            pos = nx.circular_layout(G)
        else:
            pos = nx.kamada_kawai_layout(G)
        
        # Create network visualization
        edge_x = []
        edge_y = []
        edge_colors = []
        
        for edge in G.edges():
            x0, y0 = pos[edge[0]]
            x1, y1 = pos[edge[1]]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])
            edge_colors.append(G[edge[0]][edge[1]]['weight'])
        
        # Create edge traces
        edge_trace = go.Scatter(
            x=edge_x, y=edge_y,
            line=dict(width=1, color='gray'),
            hoverinfo='none',
            mode='lines'
        )
        
        # Create node traces
        node_x = []
        node_y = []
        node_text = []
        node_colors = []
        
        for node in G.nodes():
            x, y = pos[node]
            node_x.append(x)
            node_y.append(y)
            node_text.append(node)
            
            # Color nodes by their out-degree (how many they lead)
            out_degree = G.out_degree(node)
            node_colors.append(out_degree)
        
        node_trace = go.Scatter(
            x=node_x, y=node_y,
            mode='markers+text',
            hoverinfo='text',
            text=node_text,
            textposition="middle center",
            marker=dict(
                size=20,
                color=node_colors,
                colorscale='Viridis',
                showscale=True,
                colorbar=dict(title="Out-degree (Leadership)")
            )
        )
        
        # Create figure
        fig_network = go.Figure(data=[edge_trace, node_trace],
                               layout=go.Layout(
                                   title=f'{network_type} Network (threshold: {edge_threshold})',
                                   titlefont_size=16,
                                   showlegend=False,
                                   hovermode='closest',
                                   margin=dict(b=20,l=5,r=5,t=40),
                                   annotations=[ dict(
                                       text="Node color indicates leadership (out-degree)",
                                       showarrow=False,
                                       xref="paper", yref="paper",
                                       x=0.005, y=-0.002,
                                       xanchor="left", yanchor="bottom",
                                       font=dict(size=12)
                                   )],
                                   xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                                   yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                                   height=600
                               ))
        
        st.plotly_chart(fig_network, use_container_width=True)
        
        # Network statistics
        st.subheader("📊 Network Statistics")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Nodes", G.number_of_nodes())
        with col2:
            st.metric("Edges", G.number_of_edges())
        with col3:
            density = nx.density(G)
            st.metric("Density", f"{density:.4f}")
        with col4:
            if G.number_of_edges() > 0:
                avg_clustering = nx.average_clustering(G)
                st.metric("Avg Clustering", f"{avg_clustering:.4f}")
        
        # Top leaders and laggers
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("🎯 Top Leaders (High Out-degree)")
            out_degrees = dict(G.out_degree())
            top_leaders = sorted(out_degrees.items(), key=lambda x: x[1], reverse=True)[:10]
            leaders_df = pd.DataFrame(top_leaders, columns=['Stock', 'Out-degree'])
            st.dataframe(leaders_df)
        
        with col2:
            st.subheader("🎯 Top Laggers (High In-degree)")
            in_degrees = dict(G.in_degree())
            top_laggers = sorted(in_degrees.items(), key=lambda x: x[1], reverse=True)[:10]
            laggers_df = pd.DataFrame(top_laggers, columns=['Stock', 'In-degree'])
            st.dataframe(laggers_df)
    
    else:
        st.warning("No edges found with the current threshold. Try lowering the edge correlation threshold.")

with tab3:
    st.header("📈 Lead-Lag Patterns")
    
    # Distribution of correlations
    st.subheader("📊 Correlation Distributions")
    
    fig_dist = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Overnight-Lead-Daytime", "Daytime-Lead-Overnight")
    )
    
    # Overnight-lead-daytime distribution
    overnight_corrs = overnight_lead_matrix[overnight_lead_matrix != 0].flatten()
    fig_dist.add_trace(
        go.Histogram(x=overnight_corrs, name="Overnight-Lead", nbinsx=30),
        row=1, col=1
    )
    
    # Daytime-lead-overnight distribution
    daytime_corrs = daytime_lead_matrix[daytime_lead_matrix != 0].flatten()
    fig_dist.add_trace(
        go.Histogram(x=daytime_corrs, name="Daytime-Lead", nbinsx=30),
        row=1, col=2
    )
    
    fig_dist.update_layout(height=400, showlegend=False)
    fig_dist.update_xaxes(title_text="Correlation", row=1, col=1)
    fig_dist.update_xaxes(title_text="Correlation", row=1, col=2)
    fig_dist.update_yaxes(title_text="Frequency", row=1, col=1)
    
    st.plotly_chart(fig_dist, use_container_width=True)
    
    # Asymmetry analysis
    st.subheader("⚖️ Lead-Lag Asymmetry")
    
    col1, col2 = st.columns(2)
    
    with col1:
        overnight_mean = np.mean(np.abs(overnight_corrs))
        st.metric("Avg |Overnight-Lead| Correlation", f"{overnight_mean:.4f}")
        
        overnight_positive = np.sum(overnight_corrs > 0)
        overnight_negative = np.sum(overnight_corrs < 0)
        st.metric("Positive/Negative Ratio (Overnight-Lead)", f"{overnight_positive}/{overnight_negative}")
    
    with col2:
        daytime_mean = np.mean(np.abs(daytime_corrs))
        st.metric("Avg |Daytime-Lead| Correlation", f"{daytime_mean:.4f}")
        
        daytime_positive = np.sum(daytime_corrs > 0)
        daytime_negative = np.sum(daytime_corrs < 0)
        st.metric("Positive/Negative Ratio (Daytime-Lead)", f"{daytime_positive}/{daytime_negative}")
    
    # Tug-of-war evidence
    if overnight_mean > daytime_mean:
        st.success("✅ Overnight-lead relationships are stronger - evidence of tug-of-war!")
    else:
        st.info("ℹ️ Daytime-lead relationships are stronger")

with tab4:
    st.header("🔍 Stock Pair Analysis")
    
    # Select stocks for detailed analysis
    col1, col2 = st.columns(2)
    
    with col1:
        stock1 = st.selectbox("Select Leader Stock", ticker_list, key="leader")
    
    with col2:
        stock2 = st.selectbox("Select Lagger Stock", ticker_list, key="lagger")
    
    if stock1 != stock2:
        # Get data for selected stocks
        data1 = processed_data[stock1]
        data2 = processed_data[stock2]
        
        # Align data
        common_dates = data1.index.intersection(data2.index)
        data1_aligned = data1.loc[common_dates].tail(lookback_window)
        data2_aligned = data2.loc[common_dates].tail(lookback_window)
        
        # Calculate correlations
        overnight_day_corr, _ = pearsonr(
            data1_aligned['overnight_return'].dropna(),
            data2_aligned['daytime_return'].dropna()
        )
        
        day_overnight_corr, _ = pearsonr(
            data1_aligned['daytime_return'].shift(1).dropna(),
            data2_aligned['overnight_return'].dropna()
        )
        
        # Display correlations
        col1, col2 = st.columns(2)
        with col1:
            st.metric(f"{stock1} Overnight → {stock2} Daytime", f"{overnight_day_corr:.4f}")
        with col2:
            st.metric(f"{stock1} Daytime → {stock2} Overnight", f"{day_overnight_corr:.4f}")
        
        # Scatter plot
        fig_scatter = make_subplots(
            rows=1, cols=2,
            subplot_titles=(
                f"{stock1} Overnight vs {stock2} Daytime",
                f"{stock1} Daytime vs {stock2} Overnight"
            )
        )
        
        # Overnight-daytime scatter
        fig_scatter.add_trace(
            go.Scatter(
                x=data1_aligned['overnight_return'],
                y=data2_aligned['daytime_return'],
                mode='markers',
                name='Overnight-Daytime',
                opacity=0.6
            ),
            row=1, col=1
        )
        
        # Daytime-overnight scatter
        fig_scatter.add_trace(
            go.Scatter(
                x=data1_aligned['daytime_return'].shift(1),
                y=data2_aligned['overnight_return'],
                mode='markers',
                name='Daytime-Overnight',
                opacity=0.6
            ),
            row=1, col=2
        )
        
        fig_scatter.update_layout(height=400, showlegend=False)
        st.plotly_chart(fig_scatter, use_container_width=True)
        
        # Time series comparison
        st.subheader("📈 Time Series Comparison")
        
        fig_ts = go.Figure()
        
        fig_ts.add_trace(go.Scatter(
            x=data1_aligned.index,
            y=data1_aligned['overnight_return'],
            mode='lines',
            name=f'{stock1} Overnight',
            line=dict(color='blue')
        ))
        
        fig_ts.add_trace(go.Scatter(
            x=data2_aligned.index,
            y=data2_aligned['daytime_return'],
            mode='lines',
            name=f'{stock2} Daytime',
            line=dict(color='red'),
            yaxis='y2'
        ))
        
        fig_ts.update_layout(
            title=f"Lead-Lag Relationship: {stock1} → {stock2}",
            xaxis_title="Date",
            yaxis=dict(title=f"{stock1} Overnight Return", side="left"),
            yaxis2=dict(title=f"{stock2} Daytime Return", side="right", overlaying="y"),
            height=400
        )
        
        st.plotly_chart(fig_ts, use_container_width=True)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666;'>
    <p>💡 Strong negative correlations in overnight-lead-daytime relationships indicate tug-of-war behavior</p>
</div>
""", unsafe_allow_html=True)

