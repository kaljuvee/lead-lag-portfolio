import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Page configuration
st.set_page_config(
    page_title="Documentation",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Documentation")
st.markdown("Key formulas and mathematical foundations from the research")
st.markdown("---")

# Sidebar navigation
st.sidebar.header("📖 Navigation")
section = st.sidebar.selectbox(
    "Select Section",
    [
        "Overview",
        "Return Decomposition",
        "Lead-Lag Networks",
        "d-LE-SC Algorithm",
        "Portfolio Construction",
        "Performance Metrics",
        "References"
    ]
)

if section == "Overview":
    st.header("🎯 Research Overview")
    
    st.markdown("""
    This documentation provides the mathematical foundations for the **overnight vs daytime returns** 
    analysis based on the research paper by Lu et al. (2025).
    
    ### Key Contributions
    
    The research extends the tug-of-war phenomenon from individual stocks to **cross-stock networks**, 
    introducing several novel methodological contributions:
    
    1. **Return Decomposition Framework**: Mathematical decomposition of daily returns into overnight and daytime components
    2. **Lead-Lag Network Construction**: Directed correlation networks capturing cross-stock information flow
    3. **d-LE-SC Clustering Algorithm**: Specialized spectral clustering for directed lead-lag detection
    4. **Portfolio Construction Pipeline**: Three-step process for exploiting cross-stock relationships
    """)
    
    # Research timeline
    st.subheader("📅 Research Timeline")
    
    timeline_data = {
        'Year': [2019, 2021, 2023, 2025],
        'Development': [
            'Lou et al. - Individual stock tug-of-war',
            'Akbas et al. - Tug-of-war intensity',
            'Cartea et al. - Lead-lag clustering',
            'Lu et al. - Cross-stock networks'
        ],
        'Key Innovation': [
            'Overnight-daytime decomposition',
            'Cross-sectional prediction',
            'Data-driven clustering',
            'd-LE-SC algorithm'
        ]
    }
    
    timeline_df = pd.DataFrame(timeline_data)
    st.dataframe(timeline_df, use_container_width=True)

elif section == "Return Decomposition":
    st.header("🔢 Return Decomposition")
    
    st.markdown("""
    The foundation of the analysis is the decomposition of daily stock returns into 
    **overnight** and **daytime** components.
    """)
    
    st.subheader("📊 Mathematical Formulation")
    
    st.markdown("""
    ### Daily Return
    
    The daily close-to-close return for stock $i$ on day $t$ is defined as:
    """)
    
    st.latex(r"""
    r_{i,t}^{\text{close-to-close}} = \frac{P_{i,t}^{\text{adj. close}}}{P_{i,t-1}^{\text{adj. close}}} - 1
    """)
    
    st.markdown("""
    where $P_{i,t}^{\text{adj. close}}$ denotes the adjusted closing price.
    
    ### Daytime Return
    
    The daytime return captures price movements from market open to close:
    """)
    
    st.latex(r"""
    r_{i,t}^{\text{daytime}} = \frac{P_{i,t}^{\text{close}}}{P_{i,t}^{\text{open}}} - 1
    """)
    
    st.markdown("""
    ### Overnight Return
    
    The overnight return is derived from the relationship between daily and daytime returns:
    """)
    
    st.latex(r"""
    r_{i,t}^{\text{overnight}} = \frac{1 + r_{i,t}^{\text{close-to-close}}}{1 + r_{i,t}^{\text{daytime}}} - 1
    """)
    
    st.subheader("🔍 Decomposition Properties")
    
    st.markdown("""
    This decomposition ensures that:
    """)
    
    st.latex(r"""
    1 + r_{i,t}^{\text{close-to-close}} = (1 + r_{i,t}^{\text{overnight}}) \times (1 + r_{i,t}^{\text{daytime}})
    """)
    
    # Interactive example
    st.subheader("💡 Interactive Example")
    
    col1, col2 = st.columns(2)
    
    with col1:
        prev_close = st.number_input("Previous Close Price", value=100.0, step=0.01)
        current_open = st.number_input("Current Open Price", value=101.0, step=0.01)
        current_close = st.number_input("Current Close Price", value=102.0, step=0.01)
    
    with col2:
        # Calculate returns
        close_to_close = (current_close / prev_close) - 1
        daytime = (current_close / current_open) - 1
        overnight = ((1 + close_to_close) / (1 + daytime)) - 1
        
        st.metric("Close-to-Close Return", f"{close_to_close:.4f}")
        st.metric("Daytime Return", f"{daytime:.4f}")
        st.metric("Overnight Return", f"{overnight:.4f}")
        
        # Verification
        verification = (1 + overnight) * (1 + daytime) - 1
        st.metric("Verification (should equal close-to-close)", f"{verification:.4f}")

elif section == "Lead-Lag Networks":
    st.header("🌐 Lead-Lag Networks")
    
    st.markdown("""
    Lead-lag networks capture the directional relationships between overnight and daytime returns 
    across different stocks.
    """)
    
    st.subheader("📊 Correlation Matrices")
    
    st.markdown("""
    ### Overnight-Lead-Daytime Matrix
    
    For assets $i$ and $j$, the correlation between overnight returns of $i$ and daytime returns of $j$ is:
    """)
    
    st.latex(r"""
    \rho_{i,j}^{\text{overnight-lead-daytime}} = \text{Corr}\left(\{r_{i,t}^{\text{overnight}}\}, \{r_{j,t}^{\text{daytime}}\}\right)
    """)
    
    st.markdown("""
    This creates the overnight-lead-daytime matrix:
    """)
    
    st.latex(r"""
    \mathbf{M}_t^{\text{overnight-lead-daytime}} = \left[\rho_{i,j}^{\text{overnight-lead-daytime}}\right]
    """)
    
    st.markdown("""
    ### Daytime-Lead-Overnight Matrix
    
    Similarly, for daytime returns leading overnight returns:
    """)
    
    st.latex(r"""
    \rho_{i,j}^{\text{daytime-lead-overnight}} = \text{Corr}\left(\{r_{i,t-1}^{\text{daytime}}\}, \{r_{j,t}^{\text{overnight}}\}\right)
    """)
    
    st.subheader("🔄 Rolling Window Estimation")
    
    st.markdown("""
    Correlations are estimated using a rolling lookback window of $W$ trading days:
    """)
    
    st.latex(r"""
    \rho_{i,j,t} = \text{Corr}\left(\{r_{i,s}\}_{s=t-W+1}^{t}, \{r_{j,s}\}_{s=t-W+1}^{t}\right)
    """)
    
    st.markdown("""
    **Default Parameters:**
    - Lookback window: $W = 60$ trading days
    - Minimum observations: 10 days for valid correlation
    """)
    
    # Network properties
    st.subheader("🏗️ Network Properties")
    
    properties_data = {
        'Property': [
            'Directed',
            'Signed',
            'Time-varying',
            'Asymmetric',
            'Sparse'
        ],
        'Description': [
            'Edges have direction (i → j)',
            'Correlations can be positive or negative',
            'Updated daily with rolling window',
            'M[i,j] ≠ M[j,i] in general',
            'Many correlations near zero'
        ],
        'Implication': [
            'Captures lead-lag relationships',
            'Distinguishes momentum vs reversal',
            'Adapts to market conditions',
            'Reveals directional information flow',
            'Focuses on strong relationships'
        ]
    }
    
    properties_df = pd.DataFrame(properties_data)
    st.dataframe(properties_df, use_container_width=True)

elif section == "d-LE-SC Algorithm":
    st.header("🎯 d-LE-SC Algorithm")
    
    st.markdown("""
    The **directed Likelihood Estimation Spectral Clustering (d-LE-SC)** algorithm is specifically 
    designed to detect lead-lag communities in directed networks.
    """)
    
    st.subheader("🎲 Directed Stochastic Block Model")
    
    st.markdown("""
    The algorithm is based on a directed SBM with lead-lag communities. For vertices in different clusters:
    """)
    
    st.latex(r"""
    P(\text{edge } i \to j) = \begin{cases}
    1 - \eta & \text{if } i \in C_{\text{lead}}, j \in C_{\text{lag}} \\
    \eta & \text{if } i \in C_{\text{lag}}, j \in C_{\text{lead}} \\
    0.5 & \text{if } i, j \text{ in same cluster}
    \end{cases}
    """)
    
    st.markdown("""
    where $\eta \in [0, 0.5]$ is the noise parameter.
    """)
    
    st.subheader("🌊 Flow-Based Optimization")
    
    st.markdown("""
    The algorithm maximizes an objective based on **net flow** and **total flow**:
    
    ### Net Flow
    """)
    
    st.latex(r"""
    \text{NF}(C_{\text{lead}}, C_{\text{lag}}) = \sum_{i \in C_{\text{lead}}, j \in C_{\text{lag}}} (A_{ij} - A_{ji})
    """)
    
    st.markdown("""
    ### Total Flow
    """)
    
    st.latex(r"""
    \text{TF}(C_{\text{lead}}, C_{\text{lag}}) = \sum_{i \in C_{\text{lead}}, j \in C_{\text{lag}}} (A_{ij} + A_{ji})
    """)
    
    st.markdown("""
    ### Objective Function
    """)
    
    st.latex(r"""
    \max_{C_{\text{lead}}, C_{\text{lag}}} \log\left(\frac{1-\eta}{\eta}\right) \cdot \text{NF} + \log\left(\frac{1}{4\eta(1-\eta)}\right) \cdot \text{TF}
    """)
    
    st.subheader("🔄 Algorithm Steps")
    
    st.markdown("""
    **Input:** Directed adjacency matrix $\mathbf{A}_t$, number of iterations $m$
    
    **Initialize:** Random $\eta$
    
    **For** $i = 1$ to $m$:
    
    1. **Construct Hermitian matrix:**
    """)
    
    st.latex(r"""
    \mathbf{H} = i \log\left(\frac{1-\eta}{\eta}\right)(\mathbf{A}_t - \mathbf{A}_t^T) + \log\left(\frac{1}{4\eta(1-\eta)}\right)(\mathbf{A}_t + \mathbf{A}_t^T)
    """)
    
    st.markdown("""
    2. **Compute top eigenvector** $\mathbf{v}_1$ of $\mathbf{H}$
    
    3. **Create embedding** $[\Re(\mathbf{v}_1), \Im(\mathbf{v}_1)]$ and cluster via k-means
    
    4. **Update parameter:**
    """)
    
    st.latex(r"""
    \eta \leftarrow \min\left\{\frac{|C_{\text{lead}} \to C_{\text{lag}}|}{\text{TF}}, \frac{|C_{\text{lag}} \to C_{\text{lead}}|}{\text{TF}}\right\}
    """)
    
    # Algorithm visualization
    st.subheader("📊 Algorithm Convergence")
    
    # Simulate convergence
    iterations = np.arange(1, 11)
    eta_values = 0.25 * np.exp(-0.3 * iterations) + 0.1 + 0.05 * np.random.randn(10)
    eta_values = np.clip(eta_values, 0.05, 0.45)
    
    fig_convergence = go.Figure()
    fig_convergence.add_trace(go.Scatter(
        x=iterations,
        y=eta_values,
        mode='lines+markers',
        name='η parameter',
        line=dict(color='blue', width=2),
        marker=dict(size=8)
    ))
    
    fig_convergence.update_layout(
        title="Example: η Parameter Convergence",
        xaxis_title="Iteration",
        yaxis_title="η value",
        height=400
    )
    
    st.plotly_chart(fig_convergence, use_container_width=True)

elif section == "Portfolio Construction":
    st.header("📊 Portfolio Construction")
    
    st.markdown("""
    The portfolio construction follows a three-step pipeline that ensures pure cross-stock effects.
    """)
    
    st.subheader("🎯 Step 1: Clustering")
    
    st.markdown("""
    Apply d-LE-SC to the absolute lead-lag matrix:
    """)
    
    st.latex(r"""
    \mathbf{A}_t = |\mathbf{M}_t|
    """)
    
    st.markdown("""
    This produces disjoint clusters $C_{\text{lead}}$ and $C_{\text{lag}}$.
    """)
    
    st.subheader("📈 Step 2: Signal Generation")
    
    st.markdown("""
    ### Lead-Lag Score
    
    For cluster pair $(C_a, C_b)$, the average lead-lag score is:
    """)
    
    st.latex(r"""
    S_{a \to b}(t) = \frac{1}{|C_a||C_b|} \sum_{i \in C_a, j \in C_b} (\mathbf{A}_t)_{ij}
    """)
    
    st.markdown("""
    ### Leader Selection
    
    Identify the leading cluster pair:
    """)
    
    st.latex(r"""
    (C_{\text{lead}}, C_{\text{lag}}) = \arg\max_{a \neq b} S_{a \to b}(t)
    """)
    
    st.markdown("""
    ### Signal Calculation
    
    For each stock $i$ in the leading cluster, calculate the lead score:
    """)
    
    st.latex(r"""
    \text{LeadScore}_i(t) = \sum_{j} (\mathbf{A}_t)_{ij}, \quad i \in C_{\text{lead}}
    """)
    
    st.markdown("""
    Select top 50% of leaders and compute the signal:
    """)
    
    st.latex(r"""
    \text{Signal}(t) = \frac{1}{|T_{\text{lead}}|} \sum_{i \in T_{\text{lead}}} r_{i,t}
    """)
    
    st.subheader("💼 Step 3: Portfolio Formation")
    
    st.markdown("""
    ### Lag Score Calculation
    
    For each stock $j$ in the lagging cluster:
    """)
    
    st.latex(r"""
    \text{LagScore}_j(t) = \sum_{i \in C_{\text{lead}}} (\mathbf{M}_t)_{ij}
    """)
    
    st.markdown("""
    ### Position Allocation
    
    Sort laggers by LagScore and create quantiles. The portfolio return is:
    """)
    
    st.latex(r"""
    R_t^{\text{portfolio}} = \text{sgn}(\text{Signal}(t)) \left[\frac{1}{|T_{\text{top}}|} \sum_{j \in T_{\text{top}}} r_{j,t+1} - \frac{1}{|T_{\text{bottom}}|} \sum_{j \in T_{\text{bottom}}} r_{j,t+1}\right]
    """)
    
    # Portfolio construction flowchart
    st.subheader("🔄 Construction Pipeline")
    
    pipeline_data = {
        'Step': ['1. Network', '2. Clustering', '3. Signal', '4. Portfolio'],
        'Input': [
            'Return data',
            'Lead-lag matrix',
            'Leader cluster',
            'Lagger cluster'
        ],
        'Process': [
            'Calculate correlations',
            'Apply d-LE-SC',
            'Generate signal',
            'Form long-short'
        ],
        'Output': [
            'Correlation matrix',
            'Leader/lagger groups',
            'Trading signal',
            'Portfolio positions'
        ]
    }
    
    pipeline_df = pd.DataFrame(pipeline_data)
    st.dataframe(pipeline_df, use_container_width=True)

elif section == "Performance Metrics":
    st.header("📊 Performance Metrics")
    
    st.markdown("""
    The research evaluates strategies using three key metrics that jointly assess 
    accuracy, profitability, and stability.
    """)
    
    st.subheader("🎯 Hit Rate")
    
    st.markdown("""
    The proportion of days with positive portfolio returns:
    """)
    
    st.latex(r"""
    \text{Hit Rate} = \frac{1}{T} \sum_{t=1}^{T} \mathbf{1}(R_t^{\text{portfolio}} > 0)
    """)
    
    st.markdown("""
    where $\mathbf{1}(\cdot)$ is the indicator function and $T$ is the total number of trading days.
    """)
    
    st.subheader("⚡ Sharpe Ratio")
    
    st.markdown("""
    The risk-adjusted return measure:
    """)
    
    st.latex(r"""
    \text{Sharpe} = \frac{\mathbb{E}[R_t^{\text{portfolio}}]}{\text{Std}(R_t^{\text{portfolio}})}
    """)
    
    st.markdown("""
    Often annualized by multiplying by $\sqrt{252}$ for daily returns.
    """)
    
    st.subheader("📉 Calmar Ratio")
    
    st.markdown("""
    The return relative to maximum drawdown:
    """)
    
    st.latex(r"""
    \text{Calmar} = \frac{\mathbb{E}[R_t^{\text{portfolio}}]}{\max_{s \leq t'} (\max_{s \leq t'} \text{NAV}_s - \text{NAV}_{t'})}
    """)
    
    st.markdown("""
    where the Net Asset Value is:
    """)
    
    st.latex(r"""
    \text{NAV}_t = \prod_{s=1}^{t} (1 + R_s^{\text{portfolio}})
    """)
    
    st.subheader("📈 Additional Metrics")
    
    st.markdown("""
    ### Maximum Drawdown
    """)
    
    st.latex(r"""
    \text{MDD} = \max_{t} \left(\frac{\max_{s \leq t} \text{NAV}_s - \text{NAV}_t}{\max_{s \leq t} \text{NAV}_s}\right)
    """)
    
    st.markdown("""
    ### Value at Risk (VaR)
    """)
    
    st.latex(r"""
    \text{VaR}_\alpha = -\text{Quantile}_\alpha(R_t^{\text{portfolio}})
    """)
    
    st.markdown("""
    ### Conditional Value at Risk (CVaR)
    """)
    
    st.latex(r"""
    \text{CVaR}_\alpha = -\mathbb{E}[R_t^{\text{portfolio}} | R_t^{\text{portfolio}} \leq -\text{VaR}_\alpha]
    """)
    
    # Performance comparison table
    st.subheader("🏆 Research Results")
    
    results_data = {
        'Strategy': [
            'Overnight-Lead-Daytime',
            'Daytime-Lead-Overnight',
            'Close-to-Close Lead-Lag'
        ],
        'Annualized Return': ['32.11%', '18.45%', '23.35%'],
        'Sharpe Ratio': [2.37, 1.42, 1.68],
        'Hit Rate': ['57.58%', '54.23%', '55.12%'],
        'Max Drawdown': ['17.44%', '24.67%', '28.91%'],
        'Calmar Ratio': [1.84, 0.75, 0.81]
    }
    
    results_df = pd.DataFrame(results_data)
    st.dataframe(results_df, use_container_width=True)
    
    st.info("📊 **Key Finding**: Overnight-lead-daytime strategies significantly outperform alternatives")

elif section == "References":
    st.header("📚 References")
    
    st.markdown("""
    ### Primary Research Paper
    
    **Lu, Y., Zhang, N., Reinert, G., & Cucuringu, M. (2025).** *A tug of war across the market: 
    overnight-vs-daytime lead-lag networks and clustering-based portfolio strategies.* 
    Available at SSRN: [https://papers.ssrn.com/sol3/papers.cfm?abstract_id=5371952](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=5371952)
    
    ### Foundational Literature
    
    **Lou, D., Polk, C., & Skouras, S. (2019).** *A tug of war: Overnight versus intraday expected returns.* 
    Journal of Financial Economics, 134(1), 192-213.
    
    **Akbas, F., Boehmer, E., Erturk, B., & Sorescu, S. (2021).** *The tug-of-war between overnight and intraday returns.* 
    Journal of Financial and Quantitative Analysis, 56(4), 1284-1306.
    
    **Cartea, Á., Gan, L., & Zhang, S. (2023).** *Lead-lag detection and network clustering for multivariate time series with an application to the US equity market.* 
    Machine Learning, 112(4), 1335-1369.
    
    ### Network and Clustering Methods
    
    **Mantegna, R. N. (1999).** *Hierarchical structure in financial markets.* 
    European Physical Journal B, 11(1), 193-197.
    
    **Tumminello, M., Aste, T., Di Matteo, T., & Mantegna, R. N. (2005).** *A tool for filtering information in complex systems.* 
    Proceedings of the National Academy of Sciences, 102(30), 10421-10426.
    
    ### Risk Factors and Performance Attribution
    
    **Fama, E. F., & French, K. R. (1992).** *The cross‐section of expected stock returns.* 
    Journal of Finance, 47(2), 427-465.
    
    **Fama, E. F., & French, K. R. (2015).** *A five-factor asset pricing model.* 
    Journal of Financial Economics, 116(1), 1-22.
    
    **Carhart, M. M. (1997).** *On persistence in mutual fund performance.* 
    Journal of Finance, 52(1), 57-82.
    
    ### Data Sources
    
    **Center for Research in Security Prices (CRSP)** - University of Chicago Booth School of Business
    
    **Kenneth R. French Data Library** - [https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html)
    
    **Yahoo Finance API** - Real-time and historical market data
    """)
    
    st.subheader("🔗 Related Research Areas")
    
    areas_data = {
        'Research Area': [
            'Market Microstructure',
            'Behavioral Finance',
            'Network Finance',
            'Algorithmic Trading',
            'Risk Management'
        ],
        'Key Concepts': [
            'Bid-ask spreads, order flow, market making',
            'Noise traders, sentiment, behavioral biases',
            'Financial networks, contagion, systemic risk',
            'High-frequency trading, execution algorithms',
            'Portfolio optimization, risk measures'
        ],
        'Relevance': [
            'Overnight-daytime price formation',
            'Investor heterogeneity and tug-of-war',
            'Cross-stock information spillovers',
            'Strategy implementation and execution',
            'Performance evaluation and drawdown control'
        ]
    }
    
    areas_df = pd.DataFrame(areas_data)
    st.dataframe(areas_df, use_container_width=True)
    
    st.subheader("💡 Implementation Notes")
    
    st.markdown("""
    ### Software and Libraries
    
    - **Python**: Primary programming language
    - **Streamlit**: Interactive web application framework
    - **yfinance**: Yahoo Finance data access
    - **Plotly**: Interactive visualizations
    - **NumPy/Pandas**: Numerical computing and data manipulation
    - **SciPy**: Statistical functions and optimization
    - **NetworkX**: Network analysis and graph algorithms
    - **Scikit-learn**: Machine learning and clustering
    
    ### Data Considerations
    
    - **Survivorship Bias**: Use point-in-time universe selection
    - **Look-ahead Bias**: Ensure signals use only historical data
    - **Transaction Costs**: Include realistic trading costs
    - **Market Impact**: Consider price impact for large trades
    - **Corporate Actions**: Use adjusted prices for splits and dividends
    
    ### Practical Implementation
    
    - **Rebalancing**: Daily, weekly, or monthly frequency
    - **Risk Management**: Position sizing and stop-loss rules
    - **Execution**: Market orders vs limit orders
    - **Capacity**: Strategy capacity and scalability
    - **Monitoring**: Real-time performance tracking
    """)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666;'>
    <p>📖 Complete mathematical documentation for overnight vs daytime returns analysis</p>
    <p>Based on Lu et al. (2025) research paper</p>
</div>
""", unsafe_allow_html=True)

