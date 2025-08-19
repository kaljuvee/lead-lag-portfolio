import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import time

# Page configuration
st.set_page_config(
    page_title="Data Collection",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Data Collection")
st.markdown("Configure your analysis parameters and download market data")
st.markdown("---")

# Initialize session state
if 'stock_data' not in st.session_state:
    st.session_state.stock_data = None
if 'processed_data' not in st.session_state:
    st.session_state.processed_data = None

# Sidebar configuration
st.sidebar.header("📋 Data Parameters")

# Date range selection
st.sidebar.subheader("📅 Date Range")
default_end = datetime.now().date()
default_start = default_end - timedelta(days=365)  # 1 year default

start_date = st.sidebar.date_input(
    "Start Date",
    value=default_start,
    min_value=datetime(2000, 1, 1).date(),
    max_value=default_end
)

end_date = st.sidebar.date_input(
    "End Date",
    value=default_end,
    min_value=start_date,
    max_value=default_end
)

# Stock selection method
st.sidebar.subheader("📈 Stock Selection")
selection_method = st.sidebar.selectbox(
    "Selection Method",
    ["Top Market Cap", "Custom Tickers", "S&P 500"]
)

if selection_method == "Top Market Cap":
    num_stocks = st.sidebar.slider("Number of Stocks", 50, 500, 200)
elif selection_method == "Custom Tickers":
    custom_tickers = st.sidebar.text_area(
        "Enter Tickers (comma-separated)",
        "AAPL,MSFT,GOOGL,AMZN,TSLA,META,NVDA,JPM,JNJ,V"
    )
    tickers_list = [ticker.strip().upper() for ticker in custom_tickers.split(",")]

# Data collection button
if st.sidebar.button("🔄 Get Data", type="primary"):
    with st.spinner("Downloading market data..."):
        try:
            if selection_method == "Top Market Cap":
                # Use a predefined list of large cap stocks instead of scraping
                large_cap_tickers = [
                    'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA', 'META', 'TSLA', 'BRK-B', 'UNH', 'JNJ',
                    'JPM', 'V', 'PG', 'XOM', 'HD', 'CVX', 'MA', 'BAC', 'ABBV', 'PFE',
                    'AVGO', 'COST', 'DIS', 'KO', 'MRK', 'PEP', 'TMO', 'WMT', 'ABT', 'ACN',
                    'CSCO', 'LIN', 'DHR', 'VZ', 'ADBE', 'TXN', 'CRM', 'NEE', 'ORCL', 'AMD',
                    'QCOM', 'PM', 'NFLX', 'RTX', 'HON', 'UPS', 'T', 'SPGI', 'LOW', 'INTU',
                    'GS', 'AMGN', 'MS', 'CAT', 'IBM', 'CVS', 'BKNG', 'DE', 'AXP', 'BLK',
                    'GILD', 'MDT', 'LMT', 'SYK', 'TJX', 'ADP', 'TMUS', 'CI', 'VRTX', 'SCHW',
                    'MO', 'ZTS', 'FIS', 'MMM', 'PYPL', 'CB', 'SO', 'C', 'BSX', 'MDLZ',
                    'ISRG', 'DUK', 'CME', 'PLD', 'AON', 'CL', 'ITW', 'EOG', 'ICE', 'WM',
                    'GE', 'USB', 'PNC', 'APD', 'EQIX', 'SHW', 'FCX', 'NSC', 'GM', 'TGT',
                    'EMR', 'COP', 'PSA', 'GD', 'WELL', 'MCO', 'BDX', 'TFC', 'ECL', 'NOC',
                    'REGN', 'DXCM', 'COF', 'ATVI', 'KLAC', 'MRNA', 'SNPS', 'CDNS', 'MCHP', 'ADI',
                    'ORLY', 'CSX', 'SBUX', 'AMAT', 'LRCX', 'MU', 'TT', 'FISV', 'SLB', 'WDAY',
                    'PANW', 'AEP', 'ROP', 'ROST', 'PAYX', 'FAST', 'ODFL', 'EXC', 'KMB', 'CTAS',
                    'VRSK', 'CTSH', 'PCAR', 'MNST', 'NXPI', 'KHC', 'EA', 'LULU', 'IDXX', 'VRSN',
                    'ANSS', 'EW', 'BIIB', 'CHTR', 'MARSH', 'GWW', 'CPRT', 'CSGP', 'PAYX', 'MSCI',
                    'MKTX', 'ILMN', 'ALGN', 'CTVA', 'CARR', 'OTIS', 'PAYC', 'FTNT', 'DLTR', 'CERN',
                    'WBA', 'EBAY', 'SIVB', 'ZBRA', 'NTAP', 'VIAC', 'PEAK', 'JKHY', 'SWKS', 'MXIM'
                ]
                tickers_list = large_cap_tickers[:num_stocks]
            elif selection_method == "S&P 500":
                # Use a predefined list of S&P 500 stocks
                sp500_tickers = [
                    'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA', 'META', 'TSLA', 'BRK-B', 'UNH', 'JNJ',
                    'JPM', 'V', 'PG', 'XOM', 'HD', 'CVX', 'MA', 'BAC', 'ABBV', 'PFE',
                    'AVGO', 'COST', 'DIS', 'KO', 'MRK', 'PEP', 'TMO', 'WMT', 'ABT', 'ACN',
                    'CSCO', 'LIN', 'DHR', 'VZ', 'ADBE', 'TXN', 'CRM', 'NEE', 'ORCL', 'AMD',
                    'QCOM', 'PM', 'NFLX', 'RTX', 'HON', 'UPS', 'T', 'SPGI', 'LOW', 'INTU',
                    'GS', 'AMGN', 'MS', 'CAT', 'IBM', 'CVS', 'BKNG', 'DE', 'AXP', 'BLK',
                    'GILD', 'MDT', 'LMT', 'SYK', 'TJX', 'ADP', 'TMUS', 'CI', 'VRTX', 'SCHW',
                    'MO', 'ZTS', 'FIS', 'MMM', 'PYPL', 'CB', 'SO', 'C', 'BSX', 'MDLZ',
                    'ISRG', 'DUK', 'CME', 'PLD', 'AON', 'CL', 'ITW', 'EOG', 'ICE', 'WM',
                    'GE', 'USB', 'PNC', 'APD', 'EQIX', 'SHW', 'FCX', 'NSC', 'GM', 'TGT',
                    'EMR', 'COP', 'PSA', 'GD', 'WELL', 'MCO', 'BDX', 'TFC', 'ECL', 'NOC',
                    'REGN', 'DXCM', 'COF', 'ATVI', 'KLAC', 'MRNA', 'SNPS', 'CDNS', 'MCHP', 'ADI',
                    'ORLY', 'CSX', 'SBUX', 'AMAT', 'LRCX', 'MU', 'TT', 'FISV', 'SLB', 'WDAY',
                    'PANW', 'AEP', 'ROP', 'ROST', 'PAYX', 'FAST', 'ODFL', 'EXC', 'KMB', 'CTAS',
                    'VRSK', 'CTSH', 'PCAR', 'MNST', 'NXPI', 'KHC', 'EA', 'LULU', 'IDXX', 'VRSN',
                    'ANSS', 'EW', 'BIIB', 'CHTR', 'MARSH', 'GWW', 'CPRT', 'CSGP', 'PAYX', 'MSCI'
                ]
                tickers_list = sp500_tickers
            
            # Download data
            data = {}
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            for i, ticker in enumerate(tickers_list):
                try:
                    status_text.text(f"Downloading {ticker}... ({i+1}/{len(tickers_list)})")
                    stock = yf.Ticker(ticker)
                    hist = stock.history(start=start_date, end=end_date)
                    
                    if len(hist) > 0:
                        data[ticker] = hist
                    
                    progress_bar.progress((i + 1) / len(tickers_list))
                    time.sleep(0.1)  # Rate limiting
                    
                except Exception as e:
                    st.warning(f"Failed to download {ticker}: {str(e)}")
                    continue
            
            progress_bar.empty()
            status_text.empty()
            
            if data:
                st.session_state.stock_data = data
                st.success(f"✅ Successfully downloaded data for {len(data)} stocks!")
            else:
                st.error("❌ No data was successfully downloaded.")
                
        except Exception as e:
            st.error(f"❌ Error downloading data: {str(e)}")

# Display data summary
if st.session_state.stock_data:
    st.header("📊 Data Summary")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Number of Stocks", len(st.session_state.stock_data))
    
    with col2:
        total_days = len(list(st.session_state.stock_data.values())[0])
        st.metric("Trading Days", total_days)
    
    with col3:
        date_range_days = (end_date - start_date).days
        st.metric("Calendar Days", date_range_days)
    
    with col4:
        coverage = total_days / date_range_days * 100 if date_range_days > 0 else 0
        st.metric("Data Coverage", f"{coverage:.1f}%")
    
    # Process data for overnight/daytime decomposition
    if st.button("🔄 Process Returns Data", type="primary"):
        with st.spinner("Processing overnight and daytime returns..."):
            processed_data = {}
            
            for ticker, data in st.session_state.stock_data.items():
                try:
                    # Calculate returns
                    df = data.copy()
                    
                    # Close-to-close returns
                    df['close_to_close_return'] = df['Close'].pct_change()
                    
                    # Daytime returns (open to close)
                    df['daytime_return'] = (df['Close'] - df['Open']) / df['Open']
                    
                    # Overnight returns (previous close to open)
                    df['overnight_return'] = (df['Open'] - df['Close'].shift(1)) / df['Close'].shift(1)
                    
                    # Alternative calculation for overnight returns (as per paper)
                    # overnight = (1 + close_to_close) / (1 + daytime) - 1
                    df['overnight_return_alt'] = (1 + df['close_to_close_return']) / (1 + df['daytime_return']) - 1
                    
                    # Remove NaN values
                    df = df.dropna()
                    
                    processed_data[ticker] = df
                    
                except Exception as e:
                    st.warning(f"Failed to process {ticker}: {str(e)}")
                    continue
            
            st.session_state.processed_data = processed_data
            st.success(f"✅ Successfully processed returns for {len(processed_data)} stocks!")
    
    # Display sample data
    if st.session_state.processed_data:
        st.header("📋 Sample Processed Data")
        
        # Select a stock to display
        sample_ticker = st.selectbox(
            "Select stock to preview:",
            list(st.session_state.processed_data.keys())
        )
        
        if sample_ticker:
            sample_data = st.session_state.processed_data[sample_ticker]
            
            # Display recent data
            st.subheader(f"Recent data for {sample_ticker}")
            display_cols = ['Open', 'Close', 'close_to_close_return', 'overnight_return', 'daytime_return']
            st.dataframe(sample_data[display_cols].tail(10).round(4))
            
            # Plot returns comparison
            st.subheader("Returns Comparison")
            
            fig = go.Figure()
            
            # Add overnight returns
            fig.add_trace(go.Scatter(
                x=sample_data.index,
                y=sample_data['overnight_return'],
                mode='lines',
                name='Overnight Returns',
                line=dict(color='navy', width=1)
            ))
            
            # Add daytime returns
            fig.add_trace(go.Scatter(
                x=sample_data.index,
                y=sample_data['daytime_return'],
                mode='lines',
                name='Daytime Returns',
                line=dict(color='red', width=1)
            ))
            
            fig.update_layout(
                title=f"{sample_ticker} - Overnight vs Daytime Returns",
                xaxis_title="Date",
                yaxis_title="Return",
                hovermode='x unified',
                height=400
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Summary statistics
            st.subheader("Summary Statistics")
            
            stats_data = {
                'Metric': ['Mean', 'Std Dev', 'Skewness', 'Kurtosis', 'Min', 'Max'],
                'Overnight Returns': [
                    sample_data['overnight_return'].mean(),
                    sample_data['overnight_return'].std(),
                    sample_data['overnight_return'].skew(),
                    sample_data['overnight_return'].kurtosis(),
                    sample_data['overnight_return'].min(),
                    sample_data['overnight_return'].max()
                ],
                'Daytime Returns': [
                    sample_data['daytime_return'].mean(),
                    sample_data['daytime_return'].std(),
                    sample_data['daytime_return'].skew(),
                    sample_data['daytime_return'].kurtosis(),
                    sample_data['daytime_return'].min(),
                    sample_data['daytime_return'].max()
                ]
            }
            
            stats_df = pd.DataFrame(stats_data)
            st.dataframe(stats_df.round(4))
            
            # Correlation analysis
            correlation = sample_data['overnight_return'].corr(sample_data['daytime_return'])
            st.metric("Overnight-Daytime Correlation", f"{correlation:.4f}")
            
            if correlation < -0.1:
                st.success("✅ Strong negative correlation detected - evidence of tug-of-war!")
            elif correlation < 0:
                st.info("ℹ️ Negative correlation detected - some tug-of-war evidence")
            else:
                st.warning("⚠️ Positive correlation - limited tug-of-war evidence")

else:
    st.info("👆 Configure your parameters in the sidebar and click 'Get Data' to start!")
    
    # Show example of what the data will look like
    st.header("📖 What You'll Get")
    
    st.markdown("""
    Once you download the data, you'll have access to:
    
    ### 📊 Raw Market Data
    - **Open, High, Low, Close prices** for each stock
    - **Volume** information
    - **Adjusted prices** for splits and dividends
    
    ### 🔄 Processed Returns
    - **Close-to-close returns**: Traditional daily returns
    - **Overnight returns**: Previous close to current open
    - **Daytime returns**: Current open to current close
    
    ### 📈 Analysis Ready
    - Clean data with NaN values removed
    - Consistent time series across all stocks
    - Ready for correlation and network analysis
    """)

# Data export functionality
if st.session_state.processed_data:
    st.header("💾 Export Data")
    
    if st.button("📥 Download Processed Data as CSV"):
        # Combine all data into a single DataFrame
        all_data = []
        for ticker, data in st.session_state.processed_data.items():
            df = data[['close_to_close_return', 'overnight_return', 'daytime_return']].copy()
            df['ticker'] = ticker
            df['date'] = df.index
            all_data.append(df)
        
        combined_df = pd.concat(all_data, ignore_index=True)
        csv = combined_df.to_csv(index=False)
        
        st.download_button(
            label="📥 Download CSV",
            data=csv,
            file_name=f"overnight_daytime_returns_{start_date}_{end_date}.csv",
            mime="text/csv"
        )

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666;'>
    <p>💡 Tip: Start with a smaller date range and fewer stocks for faster processing, then expand as needed.</p>
</div>
""", unsafe_allow_html=True)

