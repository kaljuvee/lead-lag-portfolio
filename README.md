# Overnight vs Day Returns: Interactive Analysis

An interactive Streamlit application exploring the **tug-of-war phenomenon** between overnight and daytime returns in US equity markets, based on the groundbreaking research by Lu et al. (2025).

## 🎯 Overview

This application implements the research findings from "A tug of war across the market: overnight-vs-daytime lead-lag networks and clustering-based portfolio strategies" and provides an interactive platform to:

- **Analyze** overnight vs daytime return patterns
- **Visualize** cross-stock lead-lag networks
- **Construct** portfolios using the d-LE-SC clustering algorithm
- **Evaluate** strategy performance with comprehensive metrics

## 📊 Key Features

### 🔍 Data Collection
- Customizable date ranges (default: 1 year)
- Real-time data via yfinance API
- Top market cap stock selection
- Automatic return decomposition

### 🔗 Correlation Analysis
- Overnight-daytime correlation networks
- Interactive network visualizations
- Lead-lag relationship detection
- Cross-stock spillover analysis

### 🎯 Portfolio Construction
- **d-LE-SC clustering algorithm** implementation
- Leader-lagger identification
- Signal generation from leader stocks
- Long-short portfolio formation

### 📈 Performance Evaluation
- Comprehensive backtesting framework
- Risk-adjusted performance metrics
- Strategy comparison and analysis
- Interactive performance charts

### 📚 Documentation
- Complete mathematical formulations
- Key research formulas
- Algorithm explanations
- Implementation details

## 🚀 Quick Start

### Installation

1. Clone the repository:
```bash
git clone https://github.com/kaljuvee/lead-lag-portfolio.git
cd lead-lag-portfolio
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Run the application:
```bash
streamlit run Home.py
```

4. Open your browser to `http://localhost:8501`

### Usage

1. **Start with Data Collection**: Configure date range and download market data
2. **Explore Correlations**: Analyze overnight-daytime relationships
3. **Build Portfolios**: Apply d-LE-SC clustering and construct strategies
4. **Evaluate Performance**: Backtest and analyze risk-adjusted returns
5. **Review Documentation**: Understand the mathematical foundations

## 📖 Research Background

### The Tug-of-War Phenomenon

The financial markets exhibit a fascinating **tug-of-war** between different investor types:

- **🌙 Overnight Period**: Noise traders and retail investors drive momentum
- **☀️ Daytime Period**: Institutional arbitrageurs correct mispricings

### Cross-Stock Networks

This research extends beyond individual stocks to examine **networked trading behavior**:

- Overnight returns of leader stocks predict daytime returns of lagger stocks
- Creates exploitable cross-stock trading opportunities
- Reveals market microstructure and information flow patterns

## 🔬 Methodology

### Return Decomposition

Daily returns are decomposed into overnight and daytime components:

```
r_overnight = (1 + r_close-to-close) / (1 + r_daytime) - 1
```

### Lead-Lag Networks

Correlation matrices capture directional relationships:

```
ρ_overnight-lead-daytime = Corr({r_overnight_i,t}, {r_daytime_j,t})
```

### d-LE-SC Algorithm

Specialized spectral clustering for directed lead-lag detection:

1. Construct Hermitian matrix from lead-lag correlations
2. Compute top eigenvector and create embedding
3. Apply k-means clustering to identify leaders and laggers
4. Iteratively update noise parameter η

### Portfolio Construction

Three-step pipeline ensuring pure cross-stock effects:

1. **Network Construction**: Build lead-lag correlation matrices
2. **Clustering**: Apply d-LE-SC to identify leader/lagger groups
3. **Portfolio Formation**: Generate signals from leaders, trade laggers

## 📊 Key Research Findings

| Strategy | Annual Return | Sharpe Ratio | Hit Rate | Max Drawdown |
|----------|---------------|--------------|----------|--------------|
| Overnight-Lead-Daytime | **32.11%** | **2.37** | 57.58% | 17.44% |
| Daytime-Lead-Overnight | 18.45% | 1.42 | 54.23% | 24.67% |
| Close-to-Close Lead-Lag | 23.35% | 1.68 | 55.12% | 28.91% |

**Key Insight**: Overnight-lead-daytime strategies significantly outperform alternatives, demonstrating the power of cross-stock information spillovers.

## 🛠️ Technical Implementation

### Architecture

- **Frontend**: Streamlit for interactive web interface
- **Data**: yfinance for real-time market data
- **Visualization**: Plotly for interactive charts
- **Analytics**: NumPy, Pandas, SciPy for numerical computing
- **Networks**: NetworkX for graph analysis
- **ML**: Scikit-learn for clustering algorithms

### Performance Considerations

- Efficient correlation calculations with rolling windows
- Optimized network construction for large stock universes
- Parallel processing for portfolio backtesting
- Memory-efficient data handling

## 📚 References

**Primary Research:**
Lu, Y., Zhang, N., Reinert, G., & Cucuringu, M. (2025). *A tug of war across the market: overnight-vs-daytime lead-lag networks and clustering-based portfolio strategies.* Available at [SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=5371952)

**Foundational Literature:**
- Lou, D., Polk, C., & Skouras, S. (2019). *A tug of war: Overnight versus intraday expected returns.* Journal of Financial Economics.
- Akbas, F., Boehmer, E., Erturk, B., & Sorescu, S. (2021). *The tug-of-war between overnight and intraday returns.* Journal of Financial and Quantitative Analysis.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request. For major changes, please open an issue first to discuss what you would like to change.

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Lu et al. (2025) for the groundbreaking research
- University of Oxford and The Alan Turing Institute
- Yahoo Finance for market data access
- Streamlit community for the excellent framework

---

**Built with ❤️ using Streamlit • Data from Yahoo Finance • Research by Lu et al. (2025)**