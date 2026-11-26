import math

import streamlit as st

from app.components.ui import data_or_message, page_header, section_title


def render() -> None:
    page_header(
        "Transaction explorer",
        "Search and inspect labeled transactions from the synthetic demo workbook.",
    )
    frame = data_or_message()
    if frame is None:
        return
    controls = st.columns([1.3, 1, 1, 1])
    query = controls[0].text_input("Search row / amount / time", placeholder="e.g. 120.50")
    status = controls[1].selectbox("Class", ["All", "Fraud", "Legitimate"])
    minimum = float(frame["Amount"].min())
    maximum = float(frame["Amount"].max())
    amount_range = controls[2].slider(
        "Amount range",
        min_value=minimum,
        max_value=maximum if maximum > minimum else minimum + 1,
        value=(minimum, maximum if maximum > minimum else minimum + 1),
    )
    sort_order = controls[3].selectbox("Sort by", ["Time (newest)", "Time (oldest)", "Amount (high-low)", "Amount (low-high)"])
    filtered = frame.copy()
    filtered.insert(0, "Transaction ID", filtered.index.astype(str))
    filtered = filtered[
        filtered["Amount"].between(amount_range[0], amount_range[1])
    ]
    if status != "All":
        filtered = filtered[filtered["Class"] == (1 if status == "Fraud" else 0)]
    if query.strip():
        query_lower = query.strip().lower()
        match = (
            filtered["Transaction ID"].str.contains(query_lower, regex=False)
            | filtered["Amount"].astype(str).str.contains(query_lower, regex=False)
            | filtered["Time"].astype(str).str.contains(query_lower, regex=False)
        )
        filtered = filtered[match]
    sort_column, ascending = {
        "Time (newest)": ("Time", False),
        "Time (oldest)": ("Time", True),
        "Amount (high-low)": ("Amount", False),
        "Amount (low-high)": ("Amount", True),
    }[sort_order]
    filtered = filtered.sort_values(sort_column, ascending=ascending)
    section_title("Matching transactions", f"{len(filtered):,} records")
    page_size = 25
    pages = max(1, math.ceil(len(filtered) / page_size))
    page_number = st.number_input("Page", min_value=1, max_value=pages, value=1, step=1)
    start = (int(page_number) - 1) * page_size
    page = filtered.iloc[start : start + page_size].copy()
    page["Status"] = page["Class"].map({0: "Legitimate", 1: "Fraud"})
    st.dataframe(
        page[["Transaction ID", "Time", "Amount", "Status", *[f"V{i}" for i in range(1, 5)]]],
        use_container_width=True,
        hide_index=True,
    )
    if not page.empty:
        chosen = st.selectbox("Inspect a transaction ID", page["Transaction ID"].tolist())
        details = frame.loc[int(chosen)]
        with st.expander(f"Transaction {chosen} details"):
            st.json({column: (int(value) if column == "Class" else float(value)) for column, value in details.items()})
