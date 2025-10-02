import streamlit as st
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules

st.title("🛒 Online Retail Market Basket Analysis")

st.write("""
This app analyzes transaction data from the Online Retail II dataset to discover
frequent itemsets and association rules that can help boost sales.
""")

uploaded_file = st.file_uploader("Upload Online Retail II Excel File", type=["xlsx"])

if uploaded_file:
    data = pd.read_excel(uploaded_file, sheet_name='Year 2010-2011')
    st.write("### Raw Data Preview", data.head())

    # Cleaning
    retail = data.dropna(subset=['InvoiceNo','Description'])
    retail = retail[~retail['InvoiceNo'].astype(str).str.startswith('C')]
    retail = retail[retail['Country'] == 'United Kingdom']

    basket = (retail.groupby(['InvoiceNo','Description'])['Quantity']
              .sum().unstack().reset_index().fillna(0)
              .set_index('InvoiceNo'))

    basket_sets = basket.applymap(lambda x: 1 if x >= 1 else 0)

    # Frequent itemsets
    frequent_itemsets = apriori(basket_sets, min_support=0.01, use_colnames=True)
    frequent_itemsets = frequent_itemsets.sort_values(by='support', ascending=False)

    st.write("### Frequent Itemsets", frequent_itemsets.head(10))

    # Rules
    rules = association_rules(frequent_itemsets, metric="lift", min_threshold=1)
    rules = rules.sort_values(by='confidence', ascending=False)
    st.write("### Association Rules", rules[['antecedents','consequents','support','confidence','lift']].head(10))

    st.success("Analysis Completed!")
