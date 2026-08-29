"""
app.py
------
House Price Prediction System  -  Streamlit application.

Run it with:
    streamlit run app.py

The app has one page for every step of a real machine learning project:

    1. Problem Statement      what are we solving
    2. Dataset                look at the data (or upload your own file)
    3. EDA                    charts that explain the data
    4. Preprocessing          cleaning steps
    5. Feature Engineering    new columns we created
    6. Models & Tuning        6 models and their best settings
    7. Evaluation             scores of every model
    8. Prediction             enter a house, get its price
    9. History                every prediction is saved here
   10. Project Flow           the full journey and deployment steps
"""

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import config, data_loader, evaluation, feature_engineering, models, preprocessing

# ======================================================================
# PAGE SETTINGS  (must be the first Streamlit command)
# ======================================================================
st.set_page_config(
    page_title="House Price Prediction System",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# A little CSS to make the app look better than the default theme
st.markdown("""
<style>
    .main-title {
        font-size: 42px;
        font-weight: 800;
        background: linear-gradient(90deg, #2563eb, #7c3aed, #db2777);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0px;
    }
    .sub-title {
        font-size: 17px;
        color: #6b7280;
        margin-top: -6px;
        margin-bottom: 18px;
    }
    .step-card {
        background: rgba(37, 99, 235, 0.08);
        border-left: 5px solid #2563eb;
        border-radius: 8px;
        padding: 14px 18px;
        margin-bottom: 12px;
    }
    .result-box {
        background: linear-gradient(135deg, #2563eb, #7c3aed);
        color: white;
        border-radius: 14px;
        padding: 26px;
        text-align: center;
    }
    .result-price { font-size: 46px; font-weight: 800; margin: 6px 0; }
    .result-label { font-size: 15px; opacity: 0.9; }
    div[data-testid="stMetricValue"] { font-size: 26px; }
    .stTabs [data-baseweb="tab"] { font-size: 15px; font-weight: 600; }
</style>
""", unsafe_allow_html=True)

# Colours used in every chart so the app looks consistent
CHART_COLORS = ["#2563eb", "#7c3aed", "#db2777", "#059669", "#d97706", "#0891b2"]


# ======================================================================
# LOADING HELPERS
# Streamlit re-runs the whole file on every click, so we cache the heavy
# work. cache_data is for dataframes, cache_resource is for models.
# ======================================================================
@st.cache_data
def load_dataset():
    """Load the Kaggle training file that ships with the project."""
    return data_loader.load_default_dataset()


@st.cache_resource
def load_training_results():
    """Load the score table created by train_models.py."""
    if config.RESULTS_FILE.exists():
        return joblib.load(config.RESULTS_FILE)
    return None


@st.cache_resource
def load_model(model_name):
    """Load one saved model (.pkl) using joblib."""
    file_name = config.MODEL_FILE_PATTERN.format(name=models.get_safe_file_name(model_name))
    model_path = config.MODEL_DIR / file_name
    if model_path.exists():
        return joblib.load(model_path)
    return None


@st.cache_data
def get_category_options():
    """Collect the possible values of every dropdown from the training data."""
    df = load_dataset()
    options = {}
    for column in config.CATEGORICAL_FEATURES:
        options[column] = sorted(df[column].dropna().unique().tolist())
    return options


def get_active_dataframe():
    """
    Return the dataset the user is currently working on.
    It is either the file they uploaded, or the default Kaggle file.
    """
    if st.session_state.get("uploaded_data") is not None:
        return st.session_state["uploaded_data"], st.session_state["uploaded_name"]
    return load_dataset(), "train.csv (default Kaggle dataset)"


def money(value):
    """Show a number as money, for example 214500.0 -> $214,500"""
    return f"${value:,.0f}"


def section_header(title, subtitle):
    """Draw the coloured title used at the top of every page."""
    st.markdown(f'<p class="main-title">{title}</p>', unsafe_allow_html=True)
    st.markdown(f'<p class="sub-title">{subtitle}</p>', unsafe_allow_html=True)


def info_card(text):
    """Draw a light blue box with a short explanation inside."""
    st.markdown(f'<div class="step-card">{text}</div>', unsafe_allow_html=True)


def add_trend_line(chart, x_values, y_values):
    """
    Draw the best fit straight line on top of a scatter chart.

    numpy.polyfit(x, y, 1) gives us the slope and the intercept of the line
    y = slope * x + intercept that passes closest to all the points.
    A line going up means: when x increases, the price increases.
    """
    x_values = np.asarray(x_values, dtype=float)
    y_values = np.asarray(y_values, dtype=float)

    slope, intercept = np.polyfit(x_values, y_values, 1)
    line_x = np.array([x_values.min(), x_values.max()])

    chart.add_scatter(x=line_x, y=slope * line_x + intercept,
                      mode="lines", name="Trend line",
                      line={"color": "#db2777", "width": 3})
    return chart


# ======================================================================
# PREDICTION HISTORY HELPERS
# Every prediction is written into history/prediction_history.csv so that
# it is still there after the app is closed and opened again.
# ======================================================================
def load_history():
    """Read the history file. If it does not exist yet, return an empty table."""
    if config.HISTORY_FILE.exists():
        return pd.read_csv(config.HISTORY_FILE)
    return pd.DataFrame()


def save_to_history(record):
    """Add one prediction to the history file."""
    config.HISTORY_DIR.mkdir(exist_ok=True)
    history = load_history()
    new_row = pd.DataFrame([record])
    history = pd.concat([history, new_row], ignore_index=True)
    history.to_csv(config.HISTORY_FILE, index=False)


def clear_history():
    """Delete every saved prediction."""
    if config.HISTORY_FILE.exists():
        config.HISTORY_FILE.unlink()


# ======================================================================
# PAGE 1 : PROBLEM STATEMENT
# ======================================================================
def page_problem_statement():
    section_header("House Price Prediction System",
                   "Kaggle - House Prices: Advanced Regression Techniques")

    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader("What problem are we solving?")
        st.write("""
        A house buyer or a bank wants to know one thing before signing anything:

        **what is the fair price of this house?**

        Doing it by hand is slow and every person gives a different answer,
        because the price depends on many things at the same time - size,
        quality, locality, age, garage, number of bathrooms and so on.

        In this project we give that job to a machine learning model.
        We show the model 1460 houses that were really sold in Ames (Iowa, USA)
        along with their real selling price. The model learns the pattern and
        then predicts the price of a new house in less than a second.
        """)

        st.subheader("What type of problem is this?")
        st.write("""
        This is a **Regression** problem, because the answer we want is a
        **number** (the price).

        If the answer had been Yes/No (like "will this house sell or not"),
        it would have been a Classification problem instead.
        """)

    with col2:
        st.subheader("Project at a glance")
        st.metric("Houses in the dataset", "1,460")
        st.metric("Columns available", "81")
        st.metric("Models compared", "6")

        results = load_training_results()
        if results is not None:
            st.metric("Best model", results["best_model_name"])
            st.metric("Best accuracy (R2)",
                      f"{results['results_table'].loc[0, 'Accuracy % (R2)']}%")

    st.divider()

    st.subheader("The 12 steps we follow in this project")
    steps = [
        ("1. Problem", "Decide what we want to predict"),
        ("2. Dataset", "Collect and understand the data"),
        ("3. EDA", "Explore the data using charts"),
        ("4. Preprocessing", "Clean the data"),
        ("5. Feature Engineering", "Create new useful columns"),
        ("6. Multiple Models", "Try 6 different algorithms"),
        ("7. Hyperparameter Tuning", "Find the best settings of each model"),
        ("8. Evaluation", "Compare the models with scores"),
        ("9. Pickle File", "Save the winner model to disk"),
        ("10. Application Code", "Build this Streamlit app"),
        ("11. Deployment", "Put the app online for everyone"),
        ("12. Prediction System", "Enter a house and get its price"),
    ]

    columns = st.columns(4)
    for index, (title, description) in enumerate(steps):
        with columns[index % 4]:
            st.markdown(
                f'<div class="step-card"><b>{title}</b><br>'
                f'<span style="font-size:13px;color:#6b7280">{description}</span></div>',
                unsafe_allow_html=True)


# ======================================================================
# PAGE 2 : DATASET  (default file + upload option)
# ======================================================================
def page_dataset():
    section_header("Dataset", "Look at the data, or bring your own file")

    st.subheader("Use your own data (optional)")
    info_card("You can upload a <b>CSV</b> or an <b>Excel</b> file. "
              "It should have the same column names as the Kaggle dataset. "
              "If you upload nothing, the default Kaggle file is used.")

    upload_column, action_column = st.columns([3, 1])

    with upload_column:
        uploaded_file = st.file_uploader(
            "Upload a CSV or Excel file",
            type=["csv", "xlsx", "xls"],
            help="The file should contain the same columns as train.csv",
        )

    with action_column:
        st.write("")
        st.write("")
        if st.button("Use default dataset", width="stretch"):
            st.session_state["uploaded_data"] = None
            st.rerun()

    if uploaded_file is not None:
        try:
            uploaded_df = data_loader.load_uploaded_file(uploaded_file)

            # Check that the important columns are present
            missing_columns = data_loader.check_required_columns(
                uploaded_df, config.RAW_FEATURES)

            if missing_columns:
                st.warning(
                    f"The file is missing {len(missing_columns)} column(s) that the "
                    f"model needs: {', '.join(missing_columns[:10])}"
                    + (" ..." if len(missing_columns) > 10 else "")
                )
                st.info("You can still explore this file, but prediction on it may not work.")

            st.session_state["uploaded_data"] = uploaded_df
            st.session_state["uploaded_name"] = uploaded_file.name
            st.success(f"Loaded **{uploaded_file.name}** - "
                       f"{uploaded_df.shape[0]} rows and {uploaded_df.shape[1]} columns.")
        except Exception as error:
            st.error(f"Could not read the file: {error}")

    st.divider()

    df, source_name = get_active_dataframe()
    st.caption(f"Currently showing: **{source_name}**")

    # ---- quick numbers about the dataset ----
    st.subheader("Dataset summary")
    info = data_loader.get_basic_info(df)
    metric_columns = st.columns(len(info))
    for column, (label, value) in zip(metric_columns, info.items()):
        column.metric(label, f"{value:,}")

    # ---- the actual data ----
    tab_preview, tab_columns, tab_missing, tab_stats = st.tabs(
        ["Preview", "Columns", "Missing Values", "Statistics"])

    with tab_preview:
        rows_to_show = st.slider("How many rows do you want to see?", 5, 50, 10)
        st.dataframe(df.head(rows_to_show), width="stretch")
        st.download_button(
            "Download this dataset as CSV",
            df.to_csv(index=False).encode("utf-8"),
            file_name="dataset.csv",
            mime="text/csv",
        )

    with tab_columns:
        st.write("Every column of the dataset, its type and how many unique values it has.")
        st.dataframe(data_loader.get_column_types(df), width="stretch", height=420)

    with tab_missing:
        missing_report = data_loader.get_missing_value_report(df)
        if missing_report.empty:
            st.success("Very good - this dataset has no missing values.")
        else:
            st.write(f"**{len(missing_report)} columns** have missing values.")
            chart = px.bar(
                missing_report.head(20), x="Missing %", y="Column",
                orientation="h", color="Missing %",
                color_continuous_scale=["#93c5fd", "#2563eb", "#7c3aed"],
                title="Top 20 columns with missing values",
            )
            chart.update_layout(height=520, yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(chart, width="stretch")
            st.dataframe(missing_report, width="stretch")

    with tab_stats:
        st.write("Minimum, maximum, average and so on for every numeric column.")
        st.dataframe(df.describe().T.round(2), width="stretch", height=420)


# ======================================================================
# PAGE 3 : EDA  (Exploratory Data Analysis)
# ======================================================================
def page_eda():
    section_header("Exploratory Data Analysis",
                   "Before building any model we must understand the data")

    df, source_name = get_active_dataframe()
    st.caption(f"Charts are drawn from: **{source_name}**")

    if config.TARGET not in df.columns:
        st.error(f"This dataset has no '{config.TARGET}' column, so EDA on the price "
                 f"is not possible. Please switch back to the default dataset.")
        return

    price = df[config.TARGET]

    # ---------------- quick numbers about the price ----------------
    st.subheader("First look at the house prices")
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Cheapest house", money(price.min()))
    col2.metric("Average price", money(price.mean()))
    col3.metric("Middle price (median)", money(price.median()))
    col4.metric("Costliest house", money(price.max()))
    col5.metric("Spread (std dev)", money(price.std()))

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Price Distribution", "Correlation", "Numeric Features",
        "Categorical Features", "Key Findings"])

    # ---------------- TAB 1 : distribution of the price ----------------
    with tab1:
        info_card("The first chart is <b>skewed to the right</b>: most houses are "
                  "cheap and a few are very costly. Models do not like that shape, "
                  "so we take the <b>log</b> of the price and it becomes a nice bell "
                  "curve (second chart). That is why we use a log transform in training.")

        chart_column1, chart_column2 = st.columns(2)

        with chart_column1:
            chart = px.histogram(df, x=config.TARGET, nbins=50,
                                 title="SalePrice - original (skewed)",
                                 color_discrete_sequence=[CHART_COLORS[0]])
            chart.update_layout(height=400, bargap=0.05)
            st.plotly_chart(chart, width="stretch")

        with chart_column2:
            log_price = pd.DataFrame({"log(SalePrice)": np.log1p(price)})
            chart = px.histogram(log_price, x="log(SalePrice)", nbins=50,
                                 title="SalePrice - after log transform (balanced)",
                                 color_discrete_sequence=[CHART_COLORS[1]])
            chart.update_layout(height=400, bargap=0.05)
            st.plotly_chart(chart, width="stretch")

        st.write(f"**Skewness before log:** {price.skew():.2f} &nbsp;&nbsp; "
                 f"**after log:** {np.log1p(price).skew():.2f} "
                 "(a value near 0 means a balanced bell curve)")

        chart = px.box(df, x=config.TARGET, points="outliers",
                       title="Box plot - the dots on the right are very expensive houses",
                       color_discrete_sequence=[CHART_COLORS[2]])
        chart.update_layout(height=280)
        st.plotly_chart(chart, width="stretch")

    # ---------------- TAB 2 : correlation ----------------
    with tab2:
        info_card("Correlation tells us how strongly a column moves together with "
                  "the price. <b>+1</b> means they rise together, <b>0</b> means no "
                  "relation, <b>-1</b> means one goes up when the other goes down.")

        numeric_df = df.select_dtypes(include="number")
        correlation = numeric_df.corr()[config.TARGET].drop(config.TARGET)
        top_correlation = correlation.abs().sort_values(ascending=False).head(15)
        top_table = pd.DataFrame({
            "Feature": top_correlation.index,
            "Correlation with SalePrice": correlation[top_correlation.index].round(3).values,
        })

        chart_column1, chart_column2 = st.columns([1, 1])

        with chart_column1:
            chart = px.bar(top_table, x="Correlation with SalePrice", y="Feature",
                           orientation="h", color="Correlation with SalePrice",
                           color_continuous_scale="Blues",
                           title="Top 15 features related to the price")
            chart.update_layout(height=520, yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(chart, width="stretch")

        with chart_column2:
            heatmap_columns = list(top_correlation.index[:9]) + [config.TARGET]
            matrix = numeric_df[heatmap_columns].corr().round(2)
            chart = px.imshow(matrix, text_auto=True, aspect="auto",
                              color_continuous_scale="RdBu_r",
                              title="Correlation heatmap of the strongest features")
            chart.update_layout(height=520)
            st.plotly_chart(chart, width="stretch")

        st.dataframe(top_table, width="stretch")

    # ---------------- TAB 3 : numeric features vs price ----------------
    with tab3:
        info_card("Pick any numeric column and see how the price reacts to it. "
                  "A clear upward cloud of points means that column is useful.")

        numeric_columns = [c for c in df.select_dtypes(include="number").columns
                           if c not in [config.TARGET, "Id"]]
        default_index = numeric_columns.index("GrLivArea") if "GrLivArea" in numeric_columns else 0

        selected_column = st.selectbox("Choose a numeric column",
                                       numeric_columns, index=default_index)

        chart_column1, chart_column2 = st.columns([2, 1])

        with chart_column1:
            chart = px.scatter(df, x=selected_column, y=config.TARGET,
                               color=config.TARGET, color_continuous_scale="Viridis",
                               opacity=0.65,
                               title=f"{selected_column} vs SalePrice")
            add_trend_line(chart, df[selected_column], df[config.TARGET])
            chart.update_layout(height=430)
            st.plotly_chart(chart, width="stretch")

        with chart_column2:
            chart = px.histogram(df, x=selected_column, nbins=40,
                                 title=f"Distribution of {selected_column}",
                                 color_discrete_sequence=[CHART_COLORS[3]])
            chart.update_layout(height=430, bargap=0.05)
            st.plotly_chart(chart, width="stretch")

        correlation_value = df[[selected_column, config.TARGET]].corr().iloc[0, 1]
        st.info(f"Correlation between **{selected_column}** and **SalePrice** "
                f"is **{correlation_value:.3f}**")

    # ---------------- TAB 4 : categorical features vs price ----------------
    with tab4:
        info_card("Text columns are compared with a box plot. Each box shows where "
                  "the middle 50% of the prices of that category lie.")

        # exclude="number" gives us every non numeric (text) column
        text_columns = df.select_dtypes(exclude="number").columns.tolist()
        default_index = text_columns.index("Neighborhood") if "Neighborhood" in text_columns else 0

        selected_column = st.selectbox("Choose a text column", text_columns, index=default_index)

        chart = px.box(df, x=selected_column, y=config.TARGET, color=selected_column,
                       title=f"SalePrice for every value of {selected_column}")
        chart.update_layout(height=460, showlegend=False)
        st.plotly_chart(chart, width="stretch")

        average_price = (df.groupby(selected_column)[config.TARGET]
                         .agg(["count", "mean", "median"])
                         .round(0).sort_values("mean", ascending=False)
                         .reset_index())
        average_price.columns = [selected_column, "Number of Houses",
                                 "Average Price", "Median Price"]

        chart = px.bar(average_price, x=selected_column, y="Average Price",
                       color="Average Price", color_continuous_scale="Teal",
                       title=f"Average price by {selected_column}")
        chart.update_layout(height=400)
        st.plotly_chart(chart, width="stretch")
        st.dataframe(average_price, width="stretch")

    # ---------------- TAB 5 : summary of findings ----------------
    with tab5:
        st.subheader("What did the charts teach us?")
        findings = [
            ("Prices are skewed",
             "Most houses cost between $130k and $215k, but a few cross $500k. "
             "We fix this with a log transform before training."),
            ("Quality is the strongest signal",
             "OverallQual has the highest correlation with the price (about 0.79). "
             "A better finished house sells for much more."),
            ("Size matters a lot",
             "GrLivArea, TotalBsmtSF and 1stFlrSF are all strongly related to the price, "
             "so we combine them into one TotalSF column."),
            ("Locality changes everything",
             "Houses in NoRidge, NridgHt and StoneBr are far costlier than "
             "MeadowV or IDOTRR, even with the same size."),
            ("Some columns are almost empty",
             "PoolQC, MiscFeature, Alley and Fence are missing for most rows, "
             "so we simply do not use them."),
            ("Two rows are strange",
             "Two houses have a huge area but a very low price. They are outliers "
             "and we remove them during preprocessing."),
        ]

        for title, description in findings:
            st.markdown(f'<div class="step-card"><b>{title}</b><br>'
                        f'<span style="color:#6b7280">{description}</span></div>',
                        unsafe_allow_html=True)


# ======================================================================
# PAGE 4 : PREPROCESSING
# ======================================================================
def page_preprocessing():
    section_header("Preprocessing",
                   "Cleaning the data so that the model can actually use it")

    df, source_name = get_active_dataframe()

    info_card("A model cannot read text, cannot handle empty cells and gets "
              "confused when one column is in thousands and another is 1 to 10. "
              "Preprocessing solves all three problems.")

    st.subheader("Step by step, what we do")
    steps_table = pd.DataFrame(
        preprocessing.get_preprocessing_summary(),
        columns=["Step", "Why we do it"])
    st.dataframe(steps_table, width="stretch", hide_index=True)

    st.divider()

    # ---------------- run the cleaning live ----------------
    st.subheader("Cleaning result on the current dataset")

    rows_before = len(df)
    cleaned_df, cleaning_log = preprocessing.clean_dataset(df)
    rows_after = len(cleaned_df)

    col1, col2, col3 = st.columns(3)
    col1.metric("Rows before cleaning", f"{rows_before:,}")
    col2.metric("Rows after cleaning", f"{rows_after:,}")
    col3.metric("Rows removed", f"{rows_before - rows_after:,}")

    log_table = pd.DataFrame(cleaning_log, columns=["Cleaning action", "Rows removed"])
    st.dataframe(log_table, width="stretch", hide_index=True)

    st.divider()

    # ---------------- before / after of the outlier removal ----------------
    if config.TARGET in df.columns:
        st.subheader("The outliers we removed")
        info_card("These two houses have a very large living area but were sold "
                  "very cheap (they were partial sales). If we keep them, the model "
                  "learns a wrong rule: 'big house = cheap'.")

        chart_column1, chart_column2 = st.columns(2)

        with chart_column1:
            chart = px.scatter(df, x="GrLivArea", y=config.TARGET, opacity=0.6,
                               title="Before - notice the 2 points at bottom right",
                               color_discrete_sequence=[CHART_COLORS[2]])
            chart.update_layout(height=380)
            st.plotly_chart(chart, width="stretch")

        with chart_column2:
            chart = px.scatter(cleaned_df, x="GrLivArea", y=config.TARGET, opacity=0.6,
                               title="After - the pattern is now clean",
                               color_discrete_sequence=[CHART_COLORS[3]])
            chart.update_layout(height=380)
            st.plotly_chart(chart, width="stretch")

    st.divider()

    # ---------------- how one hot encoding looks ----------------
    st.subheader("How one hot encoding works")
    info_card("A model cannot read the word <b>Gd</b>. So every category becomes "
              "its own column holding only 0 or 1.")

    example_before = pd.DataFrame({"KitchenQual": ["Gd", "TA", "Ex", "TA"]})
    example_after = pd.DataFrame({
        "KitchenQual_Ex": [0, 0, 1, 0],
        "KitchenQual_Gd": [1, 0, 0, 0],
        "KitchenQual_TA": [0, 1, 0, 1],
    })

    example_column1, example_column2 = st.columns([1, 2])
    example_column1.caption("Before")
    example_column1.dataframe(example_before, width="stretch", hide_index=True)
    example_column2.caption("After one hot encoding")
    example_column2.dataframe(example_after, width="stretch", hide_index=True)

    st.subheader("The code that does all of this")
    st.code('''# src/preprocessing.py

numeric_pipeline = Pipeline([
    ("fill_missing", SimpleImputer(strategy="median")),   # empty cell -> median
    ("scale", StandardScaler()),                          # bring to the same range
])

categorical_pipeline = Pipeline([
    ("fill_missing", SimpleImputer(strategy="constant", fill_value="Missing")),
    ("one_hot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, MODEL_NUMERIC_FEATURES),
    ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
])''', language="python")


# ======================================================================
# PAGE 5 : FEATURE ENGINEERING
# ======================================================================
def page_feature_engineering():
    section_header("Feature Engineering",
                   "Creating new columns that explain the price better")

    info_card("Feature engineering is the step where <b>we use our own common "
              "sense</b> to help the model. The csv gives basement area, first "
              "floor area and second floor area separately - but a buyer thinks "
              "about the <b>total</b> area. So we create that column ourselves.")

    st.subheader("The 8 new columns we created")
    explanation_table = pd.DataFrame(
        feature_engineering.get_feature_explanations(),
        columns=["New Column", "Formula", "Why it helps"])
    st.dataframe(explanation_table, width="stretch", hide_index=True)

    st.divider()

    df, _ = get_active_dataframe()
    missing_columns = data_loader.check_required_columns(df, config.RAW_FEATURES)

    if missing_columns:
        st.warning("The current dataset does not have all the columns needed for "
                   "feature engineering. Switch back to the default dataset to see this live.")
        return

    engineered_df = feature_engineering.add_engineered_features(df)

    st.subheader("See it happen on real rows")
    show_column1, show_column2 = st.columns(2)

    with show_column1:
        st.caption("Original columns")
        st.dataframe(df[["TotalBsmtSF", "1stFlrSF", "2ndFlrSF", "FullBath",
                         "HalfBath", "YearBuilt", "YrSold"]].head(8),
                     width="stretch")

    with show_column2:
        st.caption("New columns created from them")
        st.dataframe(engineered_df[config.ENGINEERED_FEATURES].head(8),
                     width="stretch")

    st.divider()

    # ---------------- do the new columns actually help? ----------------
    if config.TARGET in engineered_df.columns:
        st.subheader("Do the new columns really help?")
        info_card("We check the correlation of each new column with the price. "
                  "A high value means the new column is genuinely useful.")

        correlations = []
        for column in config.ENGINEERED_FEATURES:
            correlation_value = engineered_df[[column, config.TARGET]].corr().iloc[0, 1]
            correlations.append({"New Feature": column,
                                 "Correlation with SalePrice": round(correlation_value, 3)})

        correlation_table = pd.DataFrame(correlations).sort_values(
            "Correlation with SalePrice", ascending=False)

        chart_column1, chart_column2 = st.columns([1, 1])

        with chart_column1:
            chart = px.bar(correlation_table, x="Correlation with SalePrice",
                           y="New Feature", orientation="h",
                           color="Correlation with SalePrice",
                           color_continuous_scale="Purples",
                           title="Strength of the new features")
            chart.update_layout(height=420, yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(chart, width="stretch")

        with chart_column2:
            chart = px.scatter(engineered_df, x="TotalSF", y=config.TARGET,
                               color="OverallQual", color_continuous_scale="Turbo",
                               opacity=0.7,
                               title="TotalSF vs SalePrice (colour = quality)")
            add_trend_line(chart, engineered_df["TotalSF"], engineered_df[config.TARGET])
            chart.update_layout(height=420)
            st.plotly_chart(chart, width="stretch")

        best_feature = correlation_table.iloc[0]
        st.success(f"Our best new feature is **{best_feature['New Feature']}** with a "
                   f"correlation of **{best_feature['Correlation with SalePrice']}** - "
                   f"stronger than most original columns.")

    st.subheader("The code that creates them")
    st.code('''# src/feature_engineering.py

data["TotalSF"] = data["TotalBsmtSF"] + data["1stFlrSF"] + data["2ndFlrSF"]
data["TotalBath"] = data["FullBath"] + (0.5 * data["HalfBath"])
data["HouseAge"] = data["YrSold"] - data["YearBuilt"]
data["RemodAge"] = data["YrSold"] - data["YearRemodAdd"]
data["IsRemodelled"] = (data["YearRemodAdd"] != data["YearBuilt"]).astype(int)
data["HasGarage"] = (data["GarageArea"] > 0).astype(int)
data["HasFireplace"] = (data["Fireplaces"] > 0).astype(int)
data["QualityArea"] = data["OverallQual"] * data["GrLivArea"]''', language="python")


# ======================================================================
# PAGE 6 : MODELS AND HYPERPARAMETER TUNING
# ======================================================================
def page_models():
    section_header("Models and Hyperparameter Tuning",
                   "We do not guess the best model - we try 6 and let the scores decide")

    results = load_training_results()
    if results is None:
        st.error("No trained models found. Please run `python train_models.py` first.")
        return

    st.subheader("The 6 models we compared")
    descriptions = models.get_model_descriptions()
    results_table = results["results_table"]

    for index, row in results_table.iterrows():
        model_name = row["Model"]
        is_winner = (model_name == results["best_model_name"])

        with st.expander(
                f"{'WINNER  ' if is_winner else ''}{model_name}  -  "
                f"Accuracy {row['Accuracy % (R2)']}%",
                expanded=is_winner):

            st.write(descriptions.get(model_name, ""))

            metric_column1, metric_column2, metric_column3, metric_column4 = st.columns(4)
            metric_column1.metric("Accuracy (R2)", f"{row['Accuracy % (R2)']}%")
            metric_column2.metric("RMSE", money(row["RMSE"]))
            metric_column3.metric("MAE", money(row["MAE"]))
            metric_column4.metric("Training time", f"{row['Training Time (s)']} s")

            best_params = results["best_params"].get(model_name, {})
            if best_params:
                st.write("**Best settings found by GridSearchCV:**")
                clean_params = {key.replace("regressor__model__", ""): value
                                for key, value in best_params.items()}
                st.json(clean_params)
            else:
                st.caption("This model has no settings to tune.")

    st.divider()

    # ---------------- explanation of tuning ----------------
    st.subheader("What is hyperparameter tuning?")
    info_card("A <b>hyperparameter</b> is a setting we choose before training, "
              "for example <i>how many trees should the Random Forest have?</i> "
              "Nobody knows the best value, so <b>GridSearchCV</b> tries every "
              "value we list, checks each one with 5-fold cross validation, and "
              "keeps the winner.")

    tuning_column1, tuning_column2 = st.columns([1, 1])

    with tuning_column1:
        st.write("**The values we asked GridSearchCV to try**")
        grid_rows = []
        for model_name, grid in models.get_param_grids().items():
            if grid:
                for parameter, values in grid.items():
                    grid_rows.append({
                        "Model": model_name,
                        "Setting": parameter.replace("regressor__model__", ""),
                        "Values tried": str(values),
                    })
            else:
                grid_rows.append({"Model": model_name, "Setting": "-",
                                  "Values tried": "nothing to tune"})
        st.dataframe(pd.DataFrame(grid_rows), width="stretch", hide_index=True)

    with tuning_column2:
        st.write("**How 5-fold cross validation works**")
        st.markdown("""
        1. Split the training data into 5 equal parts.
        2. Train on 4 parts, test on the 1 part left out.
        3. Repeat 5 times so every part gets tested once.
        4. Take the average score.

        This way the score is not luck - it was checked 5 times on
        5 different pieces of data.
        """)
        cv_chart = px.bar(results_table, x="Model", y="CV Score",
                          color="CV Score", color_continuous_scale="Blues",
                          title="Cross validation score of each model")
        cv_chart.update_layout(height=330, yaxis_range=[0.7, 1.0])
        st.plotly_chart(cv_chart, width="stretch")

    st.subheader("The training code")
    st.code('''# train_models.py

pipeline = preprocessing.build_model_pipeline(model)

search = GridSearchCV(
    estimator=pipeline,
    param_grid=all_grids[model_name],
    cv=5,                 # 5-fold cross validation
    scoring="r2",         # we want the highest R2 score
    n_jobs=-1,            # use all CPU cores
)
search.fit(X_train, y_train)

best_model = search.best_estimator_
joblib.dump(best_model, "models/best_model.pkl")   # the pickle file''',
            language="python")


# ======================================================================
# PAGE 7 : EVALUATION
# ======================================================================
def page_evaluation():
    section_header("Model Evaluation",
                   "Which model should we finally use, and how good is it?")

    results = load_training_results()
    if results is None:
        st.error("No trained models found. Please run `python train_models.py` first.")
        return

    results_table = results["results_table"]
    best_name = results["best_model_name"]
    best_row = results_table.iloc[0]

    # ---------------- winner banner ----------------
    st.markdown(
        f'<div class="result-box">'
        f'<div class="result-label">BEST MODEL</div>'
        f'<div class="result-price">{best_name}</div>'
        f'<div class="result-label">Accuracy (R2) {best_row["Accuracy % (R2)"]}%'
        f' &nbsp;|&nbsp; Average error {money(best_row["MAE"])}</div>'
        f'</div>', unsafe_allow_html=True)

    st.write("")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Trained on", f"{results['training_rows']} rows")
    col2.metric("Tested on", f"{results['testing_rows']} rows")
    col3.metric("Features used", results["feature_count"])
    col4.metric("Trained at", results["trained_on"])

    st.divider()

    tab1, tab2, tab3, tab4 = st.tabs([
        "Score Table", "Comparison Charts", "Feature Importance", "What do the scores mean?"])

    # ---------------- TAB 1 : the score table ----------------
    with tab1:
        st.subheader("Every model, side by side")
        # column_config draws the accuracy as a progress bar, which is much
        # easier to read than a plain number
        st.dataframe(
            results_table,
            width="stretch", hide_index=True,
            column_config={
                "Accuracy % (R2)": st.column_config.ProgressColumn(
                    "Accuracy % (R2)", min_value=0, max_value=100,
                    format="%.2f%%"),
                "RMSE": st.column_config.NumberColumn("RMSE", format="$%.0f"),
                "MAE": st.column_config.NumberColumn("MAE", format="$%.0f"),
            })

        st.caption("Sorted by accuracy. The top row is the model saved as best_model.pkl")

        st.subheader("Is the model overfitting?")
        info_card("<b>Overfitting</b> means the model memorised the training data "
                  "instead of learning the pattern. We catch it by comparing the "
                  "training score with the test score. A small gap is healthy.")

        overfit_rows = []
        for model_name in results_table["Model"]:
            train_accuracy = results["train_scores"][model_name]["Accuracy %"]
            test_accuracy = results["test_scores"][model_name]["Accuracy %"]
            gap = round(train_accuracy - test_accuracy, 2)
            overfit_rows.append({
                "Model": model_name,
                "Train Accuracy %": train_accuracy,
                "Test Accuracy %": test_accuracy,
                "Gap": gap,
                "Comment": "Healthy" if gap < 8 else ("Slight overfit" if gap < 20 else "Overfitting"),
            })
        st.dataframe(pd.DataFrame(overfit_rows), width="stretch", hide_index=True)

    # ---------------- TAB 2 : comparison charts ----------------
    with tab2:
        chart_column1, chart_column2 = st.columns(2)

        with chart_column1:
            chart = px.bar(results_table, x="Accuracy % (R2)", y="Model",
                           orientation="h", color="Accuracy % (R2)",
                           color_continuous_scale="Greens", text="Accuracy % (R2)",
                           title="Accuracy of every model (higher is better)")
            chart.update_layout(height=400, yaxis={"categoryorder": "total ascending"},
                                xaxis_range=[70, 100])
            st.plotly_chart(chart, width="stretch")

        with chart_column2:
            chart = px.bar(results_table, x="RMSE", y="Model",
                           orientation="h", color="RMSE",
                           color_continuous_scale="Reds_r",
                           title="Error in dollars (lower is better)")
            chart.update_layout(height=400, yaxis={"categoryorder": "total descending"})
            st.plotly_chart(chart, width="stretch")

        # accuracy vs speed
        chart = px.scatter(results_table, x="Training Time (s)", y="Accuracy % (R2)",
                           size="MAE", color="Model", text="Model",
                           color_discrete_sequence=CHART_COLORS,
                           title="Accuracy vs training time (bubble size = average error)")
        chart.update_traces(textposition="top center")
        chart.update_layout(height=420, showlegend=False)
        st.plotly_chart(chart, width="stretch")

    # ---------------- TAB 3 : feature importance ----------------
    with tab3:
        st.subheader("Which columns influenced the price the most?")
        info_card("The trained model can tell us how much it used each column. "
                  "This is very useful to explain the model to a business team.")

        chosen_model_name = st.selectbox("Choose a model", results_table["Model"].tolist())
        chosen_model = load_model(chosen_model_name)

        if chosen_model is None:
            st.warning("That model file was not found.")
        else:
            importance = evaluation.get_feature_importance(chosen_model, top_n=15)
            if importance is None:
                st.info("This model does not expose feature importance.")
            else:
                chart = px.bar(importance, x="Importance", y="Feature",
                               orientation="h", color="Importance",
                               color_continuous_scale="Viridis",
                               title=f"Top 15 features used by {chosen_model_name}")
                chart.update_layout(height=520, yaxis={"categoryorder": "total ascending"})
                st.plotly_chart(chart, width="stretch")
                st.dataframe(importance, width="stretch", hide_index=True)

    # ---------------- TAB 4 : meaning of the metrics ----------------
    with tab4:
        st.subheader("The scores in plain English")
        metric_table = pd.DataFrame(evaluation.get_metric_explanations(),
                                    columns=["Metric", "What it means"])
        st.dataframe(metric_table, width="stretch", hide_index=True)

        st.subheader("Example")
        st.write(f"""
        Our best model **{best_name}** has:

        - **Accuracy (R2) = {best_row['Accuracy % (R2)']}%** -> it explains about
          {best_row['Accuracy % (R2)']:.0f}% of the reason why one house costs more than another.
        - **MAE = {money(best_row['MAE'])}** -> on average the prediction is off by
          about {money(best_row['MAE'])}.
        - **MAPE = {best_row['MAPE %']}%** -> that error is roughly
          {best_row['MAPE %']}% of the real price.

        For a house market where prices go from $35,000 to $755,000, this is a
        very usable result.
        """)


# ======================================================================
# PAGE 8 : PREDICTION
# ======================================================================
def build_input_form(category_options):
    """
    Draw the input form and return the values as a one row dataframe.
    The inputs are grouped so that the form does not look scary.
    """
    user_values = {}

    group1, group2 = st.columns(2)

    with group1:
        st.markdown("##### Size of the house")
        for column in ["GrLivArea", "1stFlrSF", "2ndFlrSF", "TotalBsmtSF", "LotArea"]:
            label, minimum, maximum, default, step, help_text = config.NUMERIC_INPUT_SETTINGS[column]
            user_values[column] = st.number_input(label, minimum, maximum, default, step,
                                                  help=help_text, key=f"input_{column}")

    with group2:
        st.markdown("##### Rooms and bathrooms")
        for column in ["TotRmsAbvGrd", "FullBath", "HalfBath", "Fireplaces", "OverallQual"]:
            label, minimum, maximum, default, step, help_text = config.NUMERIC_INPUT_SETTINGS[column]
            user_values[column] = st.number_input(label, minimum, maximum, default, step,
                                                  help=help_text, key=f"input_{column}")

    group3, group4 = st.columns(2)

    with group3:
        st.markdown("##### Age and garage")
        for column in ["YearBuilt", "YearRemodAdd", "YrSold", "GarageCars", "GarageArea"]:
            label, minimum, maximum, default, step, help_text = config.NUMERIC_INPUT_SETTINGS[column]
            user_values[column] = st.number_input(label, minimum, maximum, default, step,
                                                  help=help_text, key=f"input_{column}")

    with group4:
        st.markdown("##### Location and quality")
        for column in config.CATEGORICAL_FEATURES:
            options = category_options[column]
            label = config.CATEGORICAL_INPUT_LABELS[column]

            # show "Gd (Good)" instead of only "Gd"
            def make_label(value):
                meaning = config.CATEGORY_MEANINGS.get(value)
                return f"{value} ({meaning})" if meaning else value

            default_index = options.index("TA") if "TA" in options else 0
            user_values[column] = st.selectbox(label, options, index=default_index,
                                               format_func=make_label,
                                               key=f"input_{column}")

    return pd.DataFrame([user_values])[config.RAW_FEATURES]


def page_prediction():
    section_header("Prediction System",
                   "Enter the details of a house and get its estimated price")

    results = load_training_results()
    if results is None:
        st.error("No trained models found. Please run `python train_models.py` first.")
        return

    results_table = results["results_table"]
    category_options = get_category_options()

    # ---------------- choose the model ----------------
    st.subheader("1. Choose the model")
    info_card("Every model is already trained and saved as a <b>.pkl</b> file. "
              "Pick any one of them and see how the prediction changes.")

    model_column, score_column = st.columns([2, 3])

    with model_column:
        model_names = results_table["Model"].tolist()
        selected_model_name = st.selectbox(
            "Model",
            model_names,
            index=0,
            format_func=lambda name: (
                f"{name}  -  {results_table.loc[results_table['Model'] == name, 'Accuracy % (R2)'].values[0]}%"
                + ("  (best)" if name == results["best_model_name"] else "")
            ),
        )

    selected_row = results_table[results_table["Model"] == selected_model_name].iloc[0]

    with score_column:
        st.write("**Scores of the selected model**")
        score1, score2, score3, score4 = st.columns(4)
        score1.metric("Accuracy (R2)", f"{selected_row['Accuracy % (R2)']}%")
        score2.metric("RMSE", money(selected_row["RMSE"]))
        score3.metric("MAE", money(selected_row["MAE"]))
        score4.metric("MAPE", f"{selected_row['MAPE %']}%")

    if selected_model_name == results["best_model_name"]:
        st.success(f"**{selected_model_name}** is the best model of this project.")
    else:
        best_accuracy = results_table.loc[0, "Accuracy % (R2)"]
        st.info(f"Note: **{results['best_model_name']}** scores higher "
                f"({best_accuracy}% against {selected_row['Accuracy % (R2)']}%).")

    st.divider()

    tab_single, tab_bulk = st.tabs(["Single House", "Many Houses (upload a file)"])

    # ---------------- single house prediction ----------------
    with tab_single:
        st.subheader("2. Enter the house details")

        with st.form("prediction_form"):
            input_df = build_input_form(category_options)
            submitted = st.form_submit_button("Predict the Price",
                                              width="stretch", type="primary")

        if submitted:
            model = load_model(selected_model_name)
            if model is None:
                st.error("Model file not found. Please run train_models.py again.")
                return

            # exactly the same feature steps that were used during training
            features = feature_engineering.prepare_features(input_df)
            predicted_price = float(model.predict(features)[0])

            st.markdown(
                f'<div class="result-box">'
                f'<div class="result-label">ESTIMATED SALE PRICE</div>'
                f'<div class="result-price">{money(predicted_price)}</div>'
                f'<div class="result-label">predicted by {selected_model_name}</div>'
                f'</div>', unsafe_allow_html=True)

            st.write("")

            # a realistic range around the prediction, based on the model error
            error_margin = selected_row["RMSE"]
            low_price = max(0, predicted_price - error_margin)
            high_price = predicted_price + error_margin

            df = load_dataset()
            median_price = df[config.TARGET].median()
            percentile = (df[config.TARGET] < predicted_price).mean() * 100

            result1, result2, result3, result4 = st.columns(4)
            result1.metric("Likely range (low)", money(low_price))
            result2.metric("Likely range (high)", money(high_price))
            result3.metric("Market median", money(median_price),
                           delta=money(predicted_price - median_price))
            result4.metric("Costlier than", f"{percentile:.0f}% of houses")

            # where does this house stand compared to the market
            chart = go.Figure()
            chart.add_trace(go.Histogram(x=df[config.TARGET], nbinsx=50,
                                         name="Houses in the dataset",
                                         marker_color="#c7d2fe"))
            chart.add_vline(x=predicted_price, line_width=3, line_dash="dash",
                            line_color="#db2777",
                            annotation_text=f"Your house {money(predicted_price)}",
                            annotation_position="top")
            chart.update_layout(height=360, title="Where your house stands in the market",
                                xaxis_title="SalePrice", yaxis_title="Number of houses")
            st.plotly_chart(chart, width="stretch")

            with st.expander("See the values you entered and the features created from them"):
                st.write("**Your input**")
                st.dataframe(input_df, width="stretch", hide_index=True)
                st.write("**Engineered features that went into the model**")
                st.dataframe(features[config.ENGINEERED_FEATURES],
                             width="stretch", hide_index=True)

            # ---------------- save into history ----------------
            record = {
                "Time": pd.Timestamp.now().strftime("%d-%b-%Y %H:%M:%S"),
                "Model": selected_model_name,
                "Predicted Price": round(predicted_price, 2),
                "Accuracy %": selected_row["Accuracy % (R2)"],
            }
            record.update(input_df.iloc[0].to_dict())
            save_to_history(record)
            st.toast("Prediction saved to History", icon="✅")
            st.caption("This prediction has been saved in the History page.")

    # ---------------- bulk prediction ----------------
    with tab_bulk:
        st.subheader("Predict prices for a full file")
        info_card("Upload a <b>CSV</b> or <b>Excel</b> file containing many houses. "
                  "The file must have the same column names that the model needs. "
                  "You will get the same file back with a new <b>Predicted Price</b> column.")

        with st.expander("Which columns should the file contain?"):
            st.write(", ".join(config.RAW_FEATURES))
            sample = load_dataset()[config.RAW_FEATURES].head(5)
            st.dataframe(sample, width="stretch")
            st.download_button(
                "Download a sample template file",
                sample.to_csv(index=False).encode("utf-8"),
                file_name="bulk_prediction_template.csv",
                mime="text/csv",
            )

        bulk_file = st.file_uploader("Upload the file", type=["csv", "xlsx", "xls"],
                                     key="bulk_uploader")

        if bulk_file is not None:
            try:
                bulk_df = data_loader.load_uploaded_file(bulk_file)
                missing_columns = data_loader.check_required_columns(
                    bulk_df, config.RAW_FEATURES)

                if missing_columns:
                    st.error("These required columns are missing from your file: "
                             + ", ".join(missing_columns))
                else:
                    model = load_model(selected_model_name)
                    features = feature_engineering.prepare_features(bulk_df)
                    predictions = model.predict(features)

                    output_df = bulk_df.copy()
                    output_df["Predicted Price"] = predictions.round(2)

                    st.success(f"Predicted the price of {len(output_df)} houses.")

                    summary1, summary2, summary3 = st.columns(3)
                    summary1.metric("Average predicted price", money(predictions.mean()))
                    summary2.metric("Lowest", money(predictions.min()))
                    summary3.metric("Highest", money(predictions.max()))

                    st.dataframe(output_df.head(25), width="stretch")

                    chart = px.histogram(output_df, x="Predicted Price", nbins=40,
                                         title="Distribution of the predicted prices",
                                         color_discrete_sequence=[CHART_COLORS[1]])
                    chart.update_layout(height=360, bargap=0.05)
                    st.plotly_chart(chart, width="stretch")

                    st.download_button(
                        "Download the results as CSV",
                        output_df.to_csv(index=False).encode("utf-8"),
                        file_name="predicted_house_prices.csv",
                        mime="text/csv",
                        type="primary",
                    )
            except Exception as error:
                st.error(f"Could not process the file: {error}")


# ======================================================================
# PAGE 9 : HISTORY
# ======================================================================
def page_history():
    section_header("Prediction History",
                   "Every prediction you made is stored here")

    history = load_history()

    if history.empty:
        st.info("No predictions yet. Go to the **Prediction** page and predict a house first.")
        return

    # ---------------- summary numbers ----------------
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total predictions", len(history))
    col2.metric("Average predicted price", money(history["Predicted Price"].mean()))
    col3.metric("Highest prediction", money(history["Predicted Price"].max()))
    col4.metric("Most used model", history["Model"].mode()[0])

    st.divider()

    # ---------------- filter ----------------
    filter_column1, filter_column2 = st.columns([2, 1])
    with filter_column1:
        model_filter = st.multiselect(
            "Show predictions made by these models",
            options=sorted(history["Model"].unique().tolist()),
            default=sorted(history["Model"].unique().tolist()),
        )
    with filter_column2:
        rows_to_show = st.number_input("Rows to show", 5, 500, 25, 5)

    filtered = history[history["Model"].isin(model_filter)] if model_filter else history

    st.subheader("Saved predictions (newest first)")
    st.dataframe(filtered.iloc[::-1].head(int(rows_to_show)),
                 width="stretch", hide_index=True)

    # ---------------- charts ----------------
    if len(filtered) >= 2:
        chart_column1, chart_column2 = st.columns(2)

        with chart_column1:
            trend = filtered.reset_index(drop=True).reset_index()
            trend["Prediction Number"] = trend["index"] + 1
            chart = px.line(trend, x="Prediction Number", y="Predicted Price",
                            markers=True, color_discrete_sequence=[CHART_COLORS[0]],
                            title="Predicted price over time")
            chart.update_layout(height=360)
            st.plotly_chart(chart, width="stretch")

        with chart_column2:
            model_usage = filtered["Model"].value_counts().reset_index()
            model_usage.columns = ["Model", "Times Used"]
            chart = px.pie(model_usage, names="Model", values="Times Used", hole=0.45,
                           color_discrete_sequence=CHART_COLORS,
                           title="Which model did you use the most?")
            chart.update_layout(height=360)
            st.plotly_chart(chart, width="stretch")

    st.divider()

    # ---------------- download and clear ----------------
    action_column1, action_column2 = st.columns(2)

    with action_column1:
        st.download_button(
            "Download the full history as CSV",
            history.to_csv(index=False).encode("utf-8"),
            file_name="prediction_history.csv",
            mime="text/csv",
            width="stretch",
        )

    with action_column2:
        if st.button("Clear all history", width="stretch"):
            clear_history()
            st.rerun()


# ======================================================================
# PAGE 10 : PROJECT FLOW AND DEPLOYMENT
# ======================================================================
def page_project_flow():
    section_header("Project Flow and Deployment",
                   "How this project was built, and how to put it online")

    st.subheader("The full journey")
    flow = [
        ("1. Problem Statement", "Predict the sale price of a house.",
         "Regression problem, answer is a number."),
        ("2. Dataset", "Kaggle House Prices dataset, 1460 rows and 81 columns.",
         "data/train.csv"),
        ("3. EDA", "Charts to understand the data before modelling.",
         "Price is skewed, quality and size matter the most."),
        ("4. Preprocessing", "Remove duplicates and outliers, fill missing values, scale, encode.",
         "src/preprocessing.py"),
        ("5. Feature Engineering", "Created 8 new columns such as TotalSF and HouseAge.",
         "src/feature_engineering.py"),
        ("6. Multiple Models", "Linear, Ridge, Lasso, Decision Tree, Random Forest, Gradient Boosting.",
         "src/models.py"),
        ("7. Hyperparameter Tuning", "GridSearchCV with 5-fold cross validation.",
         "train_models.py"),
        ("8. Evaluation", "R2, RMSE, MAE and MAPE on unseen test data.",
         "src/evaluation.py"),
        ("9. Pickle Files", "Every trained model saved with joblib.",
         "models/*.pkl"),
        ("10. Application Code", "This Streamlit app with 10 pages.",
         "app.py"),
        ("11. Deployment", "Streamlit Community Cloud, or any server.",
         "see the steps below"),
        ("12. Prediction System", "Single house form, bulk file upload, and history.",
         "Prediction page"),
    ]

    flow_table = pd.DataFrame(flow, columns=["Step", "What we did", "Where it lives"])
    st.dataframe(flow_table, width="stretch", hide_index=True, height=470)

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Project folder structure")
        st.code("""TrainingProject/
|
|-- app.py                  <- the Streamlit application
|-- train_models.py         <- run this to train and save models
|-- requirements.txt        <- libraries needed
|-- README.md               <- short guide
|
|-- src/                    <- reusable code
|   |-- config.py           <- all settings
|   |-- data_loader.py      <- read csv / excel
|   |-- preprocessing.py    <- cleaning + pipeline
|   |-- feature_engineering.py
|   |-- models.py           <- the 6 models
|   |-- evaluation.py       <- scores
|
|-- data/
|   |-- train.csv           <- Kaggle dataset
|
|-- models/                 <- the saved .pkl files
|   |-- best_model.pkl
|   |-- model_*.pkl
|   |-- model_results.pkl
|
|-- history/
|   |-- prediction_history.csv
|
|-- docs/
    |-- House_Price_Prediction_Guide.pdf""", language="text")

    with right:
        st.subheader("How to run it on your own laptop")
        st.code("""# 1. install the libraries (only once)
pip install -r requirements.txt

# 2. train the models (only once, takes about 1 minute)
python train_models.py

# 3. start the application
streamlit run app.py""", language="bash")

        st.subheader("How to deploy it for free")
        st.markdown("""
        **Streamlit Community Cloud** is the easiest option:

        1. Push this folder to a public GitHub repository.
        2. Open **share.streamlit.io** and sign in with GitHub.
        3. Click **New app**, choose your repository and pick `app.py`.
        4. Click **Deploy**. In two minutes you get a public link.

        Important points:
        - Push the `models/*.pkl` files too, otherwise the app has no model.
        - Keep `requirements.txt` updated, the cloud installs from it.
        - The dataset must also be in the repository (`data/train.csv`).
        """)

        st.subheader("When should we retrain?")
        st.markdown("""
        - New sales data has arrived
        - Prices in the market have changed a lot
        - The accuracy on new predictions starts falling

        Just run `python train_models.py` again - the pickle files get replaced.
        """)

    st.divider()
    st.subheader("The libraries we used")
    library_table = pd.DataFrame([
        ("streamlit", "Builds this web application using only Python."),
        ("pandas", "Reads and handles the data tables."),
        ("numpy", "Fast maths on numbers."),
        ("scikit-learn", "All the machine learning: pipeline, models, tuning, scores."),
        ("joblib", "Saves and loads the trained models as .pkl files."),
        ("plotly", "The interactive charts you see in this app."),
        ("openpyxl", "Lets pandas read Excel files."),
    ], columns=["Library", "What it does for us"])
    st.dataframe(library_table, width="stretch", hide_index=True)


# ======================================================================
# SIDEBAR AND MAIN
# ======================================================================
def main():
    """Draw the sidebar menu and open the page the user selected."""

    # remember the uploaded file between clicks
    if "uploaded_data" not in st.session_state:
        st.session_state["uploaded_data"] = None
        st.session_state["uploaded_name"] = ""

    with st.sidebar:
        st.markdown("## House Price Predictor")
        st.caption("Kaggle - Advanced Regression")

        page = st.radio(
            "Go to",
            [
                "1. Problem Statement",
                "2. Dataset",
                "3. EDA",
                "4. Preprocessing",
                "5. Feature Engineering",
                "6. Models and Tuning",
                "7. Evaluation",
                "8. Prediction",
                "9. History",
                "10. Project Flow",
            ],
            label_visibility="collapsed",
        )

        st.divider()

        # small status box so we always know if the models are ready
        results = load_training_results()
        if results is None:
            st.error("Models not trained yet.\n\nRun `python train_models.py`")
        else:
            st.success("Models are ready")
            st.caption(f"Best model: **{results['best_model_name']}**")
            st.caption(f"Accuracy: **{results['results_table'].loc[0, 'Accuracy % (R2)']}%**")
            st.caption(f"Trained on: {results['trained_on']}")

        history = load_history()
        st.caption(f"Predictions saved: **{len(history)}**")

        st.divider()
        st.caption("Built with Streamlit, scikit-learn and joblib.")

    # open the selected page
    if page.startswith("1."):
        page_problem_statement()
    elif page.startswith("2."):
        page_dataset()
    elif page.startswith("3."):
        page_eda()
    elif page.startswith("4."):
        page_preprocessing()
    elif page.startswith("5."):
        page_feature_engineering()
    elif page.startswith("6."):
        page_models()
    elif page.startswith("7."):
        page_evaluation()
    elif page.startswith("8."):
        page_prediction()
    elif page.startswith("9."):
        page_history()
    else:
        page_project_flow()


if __name__ == "__main__":
    main()
