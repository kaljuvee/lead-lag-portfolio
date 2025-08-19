import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta

# Page configuration
st.set_page_config(
    page_title="Overnight vs Day Returns Analysis",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Main title and introduction
st.title("📈 Overnight vs Day Returns: Interactive Analysis")
st.markdown("---")

# Project overview
st.header("🎯 Project Overview")

col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("""
    This interactive application explores the **tug-of-war phenomenon** between overnight and daytime returns 
    in US equity markets, based on the groundbreaking research by Lu et al. (2025).
    
    ### Key Concepts:
    
    **🌙 Overnight Returns**: Price movements from market close to next day's open
    - Driven by noise traders and retail investors
    - Often exhibit momentum patterns
    - Incorporate overnight news and global market movements
    
    **☀️ Daytime Returns**: Price movements from market open to close
    - Influenced by institutional arbitrageurs
    - Tend to reverse overnight movements
    - Reflect intraday trading dynamics and corrections
    
    **🔗 Cross-Stock Networks**: Lead-lag relationships between stocks
    - Overnight returns of some stocks predict daytime returns of others
    - Creates exploitable trading opportunities
    - Reveals market microstructure and information flow
    """)

with col2:
    st.info("""
    **📊 Application Features:**
    
    🔍 **Data Collection**
    - Customizable date ranges
    - Real-time data via yfinance
    - Top market cap stocks
    
    📈 **Correlation Analysis**
    - Overnight-daytime networks
    - Interactive visualizations
    - Lead-lag relationships
    
    🎯 **Portfolio Construction**
    - d-LE-SC clustering algorithm
    - Leader-lagger identification
    - Signal generation
    
    📊 **Performance Evaluation**
    - Backtesting framework
    - Risk-adjusted metrics
    - Strategy comparison
    
    📚 **Documentation**
    - Key formulas
    - Mathematical foundations
    - Research references
    """)

# Research background
st.header("📚 Research Background")

st.markdown("""
### The Tug-of-War Phenomenon

The financial markets exhibit a fascinating **tug-of-war** between different types of investors:

1. **Overnight Period**: Noise traders and retail investors drive momentum, often based on:
   - After-hours news and earnings announcements
   - Global market movements from other time zones
   - Emotional reactions and speculation

2. **Daytime Period**: Institutional arbitrageurs and sophisticated traders:
   - Correct overnight mispricings
   - Implement systematic strategies
   - Provide market efficiency through arbitrage

### Cross-Stock Spillover Effects

This research extends beyond individual stock analysis to examine how the tug-of-war 
**spills over across the entire market**:

- **Network Effects**: Overnight returns of leader stocks predict daytime returns of lagger stocks
- **Clustering Patterns**: Stocks form natural groups based on lead-lag relationships
- **Portfolio Opportunities**: Systematic strategies can exploit these cross-stock dynamics
""")

# Key findings
st.header("🔍 Key Research Findings")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        label="Overnight-Lead-Daytime Strategy",
        value="32.11%",
        delta="Annual Return"
    )
    st.caption("Sharpe Ratio: 2.37")

with col2:
    st.metric(
        label="Hit Rate",
        value="57.58%",
        delta="Positive Trading Days"
    )
    st.caption("Maximum Drawdown: 17.44%")

with col3:
    st.metric(
        label="Study Period",
        value="25 Years",
        delta="2000-2024"
    )
    st.caption("~630 stocks per day")

# Methodology overview
st.header("🔬 Methodology Overview")

st.markdown("""
### Three-Step Portfolio Construction Process:

1. **🌐 Network Construction**
   - Decompose daily returns into overnight and daytime components
   - Calculate lead-lag correlations between stock pairs
   - Build directed networks representing information flow

2. **🎯 Clustering Analysis**
   - Apply d-LE-SC (directed Likelihood Estimation Spectral Clustering) algorithm
   - Identify leader and lagger stock groups
   - Ensure separation to capture pure cross-stock effects

3. **📊 Portfolio Formation**
   - Generate signals from leader stocks
   - Trade lagger stocks based on leader signals
   - Implement long-short strategies with risk management
""")

# Original paper reference
st.header("📖 Original Research Paper")

st.markdown("""
**Title**: *A tug of war across the market: overnight-vs-daytime lead-lag networks and clustering-based portfolio strategies*

**Authors**: Yutong Lu, Ning Zhang, Gesine Reinert, and Mihai Cucuringu

**Institution**: University of Oxford, The Alan Turing Institute, Oxford-Man Institute

**Publication**: Available at [SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=5371952)

**Abstract**: This research demonstrates that the tug-of-war phenomenon extends beyond individual stocks 
to create networked trading behavior across the entire market. By constructing directed networks to capture 
lead-lag relations between overnight speculations and daytime corrections, the study develops a novel 
clustering-based framework for portfolio construction that generates remarkable returns and significant alphas.
""")

# Navigation guide
st.header("🧭 Navigation Guide")

st.markdown("""
Use the sidebar to navigate through different sections of the analysis:

1. **📊 Data Collection**: Set up your analysis parameters and download market data
2. **🔗 Correlations**: Explore overnight-daytime correlation networks and patterns
3. **🎯 Portfolio Construction**: Build and analyze lead-lag based trading strategies
4. **📈 Performance Evaluation**: Backtest strategies and evaluate risk-adjusted returns
5. **📚 Documentation**: Review key formulas and mathematical foundations

---

*Ready to explore the fascinating world of overnight vs daytime returns? Start with the Data Collection page!*
""")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666;'>
    <p>Built with Streamlit • Data from Yahoo Finance • Research by Lu et al. (2025)</p>
</div>
""", unsafe_allow_html=True)

