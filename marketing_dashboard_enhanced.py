import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

st.set_page_config(layout="wide", page_title="Marketing Intelligence Dashboard (Prototype)")

# ---------------- Load data ----------------
@st.cache_data
def load_data():
    marketing = pd.read_csv("marketing_cleaned_raw.csv", parse_dates=['date'])
    daily_totals = pd.read_csv("daily_totals.csv", parse_dates=['date'])
    daily_merged = pd.read_csv("daily_merged_business_marketing.csv", parse_dates=['date'])
    channel_kpis = pd.read_csv("channel_level_kpis.csv")
    return marketing, daily_totals, daily_merged, channel_kpis

marketing, daily_totals, daily_merged, channel_kpis = load_data()

# ---------------- Sidebar Filters ----------------
st.sidebar.header("Filters")
page = st.sidebar.radio("Navigate", ["Overview", "Diagnostics & Lag Analysis", "Cohort & Acquisition", "Export & Report"])

min_date = marketing['date'].min().date()
max_date = marketing['date'].max().date()
date_range = st.sidebar.date_input("Date range", value=(min_date, max_date), min_value=min_date, max_value=max_date)
selected_channels = st.sidebar.multiselect("Channels", options=sorted(marketing['channel'].unique()), default=sorted(marketing['channel'].unique()))
state_filter = st.sidebar.text_input("State (optional) — exact match, leave blank for all")

if isinstance(date_range, (list, tuple)):
    start_date, end_date = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
else:
    start_date, end_date = pd.to_datetime(date_range), pd.to_datetime(date_range)

# ---------------- Filtered Data ----------------
mkt_f = marketing[
    (marketing['date'] >= start_date) & 
    (marketing['date'] <= end_date) & 
    (marketing['channel'].isin(selected_channels))
]

dt_f = daily_totals[
    (daily_totals['date'] >= start_date) & 
    (daily_totals['date'] <= end_date)
]

dm_f = daily_merged[
    (daily_merged['date'] >= start_date) & 
    (daily_merged['date'] <= end_date)
]

if state_filter.strip():
    mkt_f = mkt_f[mkt_f['state'] == state_filter.strip()]

# ---------------- KPI Calculation ----------------
total_spend = mkt_f['spend'].sum()
total_attr_rev = mkt_f['attributed_revenue'].sum()
total_business_rev = dm_f['total_revenue'].sum() if 'total_revenue' in dm_f.columns else np.nan
total_gross_profit = dm_f['gross_profit'].sum() if 'gross_profit' in dm_f.columns else np.nan
new_customers = dm_f['new_customers'].sum() if 'new_customers' in dm_f.columns else np.nan
overall_roas = (total_attr_rev / total_spend) if total_spend > 0 else np.nan

# ---------------- Pages ----------------
if page == "Overview":
    st.title("Overview — KPIs & Trends")
    
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Total Ad Spend", f"₹ {total_spend:,.0f}")
    col2.metric("Total Attributed Revenue", f"₹ {total_attr_rev:,.0f}")
    col3.metric("Business Revenue", f"₹ {total_business_rev:,.0f}" if not np.isnan(total_business_rev) else "N/A")
    col4.metric("Gross Profit", f"₹ {total_gross_profit:,.0f}" if not np.isnan(total_gross_profit) else "N/A")
    col5.metric("Overall ROAS", f"{overall_roas:.2f}" if not np.isnan(overall_roas) else "N/A")
    
    st.markdown("---")
    st.subheader("Daily Ad Spend by Channel (stacked)")
    ts_spend = mkt_f.groupby(['date', 'channel']).spend.sum().reset_index()
    ts_spend_pivot = ts_spend.pivot(index='date', columns='channel', values='spend').fillna(0).reset_index()
    fig = px.area(
        ts_spend_pivot,
        x='date',
        y=[c for c in ts_spend_pivot.columns if c != 'date'],
        color_discrete_sequence=px.colors.qualitative.Set2,
        title="Daily Ad Spend by Channel"
    )
    st.plotly_chart(fig, use_container_width=True)
    
    st.subheader("Daily Business Revenue")
    rev_ts = dm_f[['date', 'total_revenue']].groupby('date').sum().reset_index()
    fig2 = px.line(
        rev_ts,
        x='date',
        y='total_revenue',
        color_discrete_sequence=["#00cc96"],
        title="Daily Business Total Revenue"
    )
    st.plotly_chart(fig2, use_container_width=True)

    st.markdown("---")
    st.subheader("Channel performance table")
    channel_table = mkt_f.groupby('channel').agg(
        impressions=('impressions', 'sum'),
        clicks=('clicks', 'sum'),
        spend=('spend', 'sum'),
        attributed_revenue=('attributed_revenue', 'sum'),
        campaigns=('campaign', 'nunique')
    ).reset_index()
    channel_table['ctr'] = channel_table['clicks'] / channel_table['impressions']
    channel_table['cpc'] = channel_table['spend'] / channel_table['clicks']
    channel_table['roas'] = channel_table['attributed_revenue'] / channel_table['spend']
    st.dataframe(channel_table.sort_values('spend', ascending=False).round(3), height=300)

elif page == "Diagnostics & Lag Analysis":
    st.title("Diagnostics & Lag Analysis")
    st.markdown("Estimate how ad spend leads or lags business orders (cross-correlation).")
    
    orders_cols = [c for c in dm_f.columns if 'order' in c.lower() or 'orders' in c.lower()]
    if orders_cols:
        orders = dm_f[['date', orders_cols[0]]].rename(columns={orders_cols[0]: 'orders'})
    else:
        orders = pd.DataFrame({'date': pd.date_range(start_date, end_date), 'orders': 0})
    
    max_lag = st.slider("Max lag days (both directions)", 0, 30, 14)
    results = []

    for ch in selected_channels:
        srs = mkt_f[mkt_f['channel'] == ch].groupby('date').spend.sum().reindex(pd.date_range(start_date, end_date), fill_value=0)
        ords = orders.set_index('date').reindex(pd.date_range(start_date, end_date), fill_value=0)['orders']
        lags = list(range(-max_lag, max_lag + 1))
        cors = []
        for lag in lags:
            if lag < 0:
                val = np.corrcoef(srs.shift(-lag).fillna(0), ords.fillna(0))[0, 1]
            else:
                val = np.corrcoef(srs.fillna(0), ords.shift(lag).fillna(0))[0, 1]
            cors.append(val)
        best_lag = lags[np.nanargmax(np.nan_to_num(cors, nan=-999))]
        results.append({'channel': ch, 'best_lag_days': best_lag, 'max_corr': np.nanmax(cors)})

        st.subheader(f"Channel: {ch} — correlation by lag")
        dfc = pd.DataFrame({'lag': lags, 'corr': cors})
        st.line_chart(dfc.set_index('lag')['corr'], height=250)
    
    st.table(pd.DataFrame(results))

elif page == "Cohort & Acquisition":
    st.title("Cohort & Acquisition")
    if 'new_customers' not in dm_f.columns:
        st.warning("No `new_customers` column found.")
    else:
        rev_by_ch = mkt_f.groupby(['date','channel']).attributed_revenue.sum().reset_index()
        total_rev_by_date = rev_by_ch.groupby('date').attributed_revenue.sum().reset_index().rename(columns={'attributed_revenue':'total_rev'})
        merged = rev_by_ch.merge(total_rev_by_date, on='date', how='left')
        merged['rev_share'] = merged['attributed_revenue'] / merged['total_rev']
        cust = dm_f[['date','new_customers']].copy()
        merged = merged.merge(cust, on='date', how='left').fillna(0)
        merged['new_customers_attrib'] = merged['rev_share'] * merged['new_customers']
        cohort = merged.groupby('channel').agg(total_new_customers_attr=('new_customers_attrib','sum')).reset_index().sort_values('total_new_customers_attr', ascending=False)
        st.table(cohort.round(1))
        st.markdown("Top daily-channel breakdown (sample)")
        st.dataframe(merged.sort_values(['date','rev_share'], ascending=[False,False]).head(50))

elif page == "Export & Report":
    st.title("Export & Report")
    st.sidebar.markdown("### Export Options")
    if st.sidebar.button("Download filtered marketing CSV"):
        st.download_button("Download", mkt_f.to_csv(index=False).encode('utf-8'), "marketing_filtered.csv", "text/csv")
    if st.sidebar.button("Download merged daily CSV"):
        st.download_button("Download", dm_f.to_csv(index=False).encode('utf-8'), "daily_merged_filtered.csv", "text/csv")
    st.markdown("App prototype: interactive marketing dashboard with KPI summaries, trend charts, and channel-level breakdowns.")
