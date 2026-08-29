"""
generate_guide_pdf.py
---------------------
Builds the team training handbook:

    docs/House_Price_Prediction_Guide.pdf

Run it from the project folder:

    python docs/generate_guide_pdf.py

Everything is written with the reportlab library. If you want to change the
text of the guide, edit the build_story() function at the bottom and run the
script again.
"""

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

# ----------------------------------------------------------------------
# COLOURS AND STYLES
# ----------------------------------------------------------------------
BLUE = colors.HexColor("#2563eb")
PURPLE = colors.HexColor("#7c3aed")
PINK = colors.HexColor("#db2777")
DARK = colors.HexColor("#1f2937")
GREY = colors.HexColor("#6b7280")
LIGHT = colors.HexColor("#eef2ff")
LINE = colors.HexColor("#d1d5db")

OUTPUT_FILE = Path(__file__).resolve().parent / "House_Price_Prediction_Guide.pdf"

base_styles = getSampleStyleSheet()

STYLES = {
    "cover_title": ParagraphStyle(
        "cover_title", parent=base_styles["Title"], fontSize=30, leading=36,
        textColor=BLUE, spaceAfter=10),
    "cover_sub": ParagraphStyle(
        "cover_sub", parent=base_styles["Normal"], fontSize=15, leading=21,
        textColor=DARK, alignment=TA_CENTER, spaceAfter=6),
    "cover_small": ParagraphStyle(
        "cover_small", parent=base_styles["Normal"], fontSize=11, leading=16,
        textColor=GREY, alignment=TA_CENTER),
    "part": ParagraphStyle(
        "part", parent=base_styles["Heading1"], fontSize=19, leading=24,
        textColor=PURPLE, spaceBefore=14, spaceAfter=10),
    "head": ParagraphStyle(
        "head", parent=base_styles["Heading2"], fontSize=14, leading=19,
        textColor=BLUE, spaceBefore=12, spaceAfter=6),
    "sub": ParagraphStyle(
        "sub", parent=base_styles["Heading3"], fontSize=12, leading=16,
        textColor=DARK, spaceBefore=9, spaceAfter=4),
    "body": ParagraphStyle(
        "body", parent=base_styles["Normal"], fontSize=10.5, leading=15.5,
        textColor=DARK, alignment=TA_JUSTIFY, spaceAfter=6),
    "bullet": ParagraphStyle(
        "bullet", parent=base_styles["Normal"], fontSize=10.5, leading=15.5,
        textColor=DARK, leftIndent=14, bulletIndent=4, spaceAfter=3),
    "code": ParagraphStyle(
        "code", parent=base_styles["Normal"], fontName="Courier", fontSize=8.5,
        leading=12, textColor=DARK, backColor=colors.HexColor("#f3f4f6"),
        borderPadding=7, spaceBefore=4, spaceAfter=8),
    "note": ParagraphStyle(
        "note", parent=base_styles["Normal"], fontSize=10.5, leading=15.5,
        textColor=DARK, backColor=LIGHT, borderPadding=8,
        borderColor=BLUE, borderWidth=0, spaceBefore=6, spaceAfter=8),
    "caption": ParagraphStyle(
        "caption", parent=base_styles["Normal"], fontSize=9, leading=13,
        textColor=GREY, spaceAfter=8),
}


# ----------------------------------------------------------------------
# SMALL BUILDING BLOCKS
# ----------------------------------------------------------------------
def title(text):
    return Paragraph(text, STYLES["part"])


def heading(text):
    return Paragraph(text, STYLES["head"])


def subheading(text):
    return Paragraph(text, STYLES["sub"])


def body(text):
    return Paragraph(text, STYLES["body"])


def note(text):
    return Paragraph(text, STYLES["note"])


def caption(text):
    return Paragraph(text, STYLES["caption"])


def bullets(items):
    """Turn a list of strings into bullet points."""
    return [Paragraph(item, STYLES["bullet"], bulletText="•") for item in items]


def code_block(text):
    """Show code in a grey box. Line breaks are kept."""
    safe = text.replace("&", "and").replace("<", "&lt;").replace(">", "&gt;")
    safe = safe.replace("\n", "<br/>").replace(" ", "&nbsp;")
    return Paragraph(safe, STYLES["code"])


def data_table(rows, column_widths, header_color=BLUE, font_size=9):
    """Build a clean table. The first row is treated as the header."""
    table_data = []
    for row_index, row in enumerate(rows):
        style = STYLES["body"] if row_index else STYLES["body"]
        table_data.append([Paragraph(str(cell), ParagraphStyle(
            f"cell{row_index}", parent=style, fontSize=font_size, leading=font_size + 3.5,
            textColor=colors.white if row_index == 0 else DARK,
            fontName="Helvetica-Bold" if row_index == 0 else "Helvetica",
            spaceAfter=0)) for cell in row])

    table = Table(table_data, colWidths=column_widths, repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), header_color),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f9fafb")]),
        ("GRID", (0, 0), (-1, -1), 0.4, LINE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    return table


def page_decorations(canvas, document):
    """Draw the coloured bar on top and the page number at the bottom."""
    canvas.saveState()
    width, height = A4

    # top bar
    canvas.setFillColor(BLUE)
    canvas.rect(0, height - 1.0 * cm, width, 1.0 * cm, stroke=0, fill=1)
    canvas.setFillColor(colors.white)
    canvas.setFont("Helvetica-Bold", 9)
    canvas.drawString(2 * cm, height - 0.68 * cm, "HOUSE PRICE PREDICTION SYSTEM")
    canvas.setFont("Helvetica", 8)
    canvas.drawRightString(width - 2 * cm, height - 0.68 * cm,
                           "Project Guide and Team Training Handbook")

    # bottom line and page number
    canvas.setStrokeColor(LINE)
    canvas.line(2 * cm, 1.5 * cm, width - 2 * cm, 1.5 * cm)
    canvas.setFillColor(GREY)
    canvas.setFont("Helvetica", 8)
    canvas.drawCentredString(width / 2, 1.0 * cm, f"Page {document.page}")
    canvas.restoreState()


# ----------------------------------------------------------------------
# THE CONTENT OF THE GUIDE
# ----------------------------------------------------------------------
def build_story():
    """Return the full list of elements that make up the PDF."""
    story = []
    full = 17 * cm

    # ==================================================================
    # COVER
    # ==================================================================
    story.append(Spacer(1, 4 * cm))
    story.append(Paragraph("House Price<br/>Prediction System", STYLES["cover_title"]))
    story.append(Spacer(1, 0.6 * cm))
    story.append(Paragraph("Complete Project Guide<br/>and Team Training Handbook",
                           STYLES["cover_sub"]))
    story.append(Spacer(1, 1.2 * cm))
    story.append(Paragraph(
        "Machine Learning project built on the Kaggle dataset<br/>"
        "<b>House Prices - Advanced Regression Techniques</b>",
        STYLES["cover_small"]))
    story.append(Spacer(1, 2.5 * cm))

    story.append(data_table([
        ["Item", "Detail"],
        ["Goal", "Predict the sale price of a house"],
        ["Problem type", "Regression (the answer is a number)"],
        ["Dataset", "1460 houses, 81 columns"],
        ["Models compared", "6 (Linear, Ridge, Lasso, Decision Tree, Random Forest, Gradient Boosting)"],
        ["Best model", "Gradient Boosting, 91.24% accuracy (R2)"],
        ["Average error", "About 16,100 dollars (MAE)"],
        ["Technology", "Python, scikit-learn, Streamlit, joblib, plotly"],
    ], [4.5 * cm, 12.5 * cm]))

    story.append(Spacer(1, 1.5 * cm))
    story.append(Paragraph("Read this handbook once and you will be able to explain "
                           "the whole project to anyone.", STYLES["cover_small"]))
    story.append(PageBreak())

    # ==================================================================
    # CONTENTS
    # ==================================================================
    story.append(title("What is inside this handbook"))
    story.append(data_table([
        ["Part", "Topic", "Who should read it"],
        ["Part 1", "The project explained in simple words", "Everyone"],
        ["Part 2", "The data we used", "Everyone"],
        ["Part 3", "The code, file by file", "Developers"],
        ["Part 4", "Machine learning words in simple English", "Everyone"],
        ["Part 5", "Results and what they mean", "Everyone"],
        ["Part 6", "How to run and deploy the project", "Developers"],
        ["Part 7", "How to train the team (session plan)", "The trainer"],
        ["Part 8", "Questions the team will ask, with answers", "The trainer"],
        ["Part 9", "Glossary", "Everyone"],
    ], [2.5 * cm, 9.5 * cm, 5 * cm]))

    story.append(Spacer(1, 0.8 * cm))
    story.append(note("<b>How to use this handbook.</b> If you only have 10 minutes, "
                      "read Part 1 and Part 5. If you are going to teach the team, "
                      "read Part 7 and Part 8 carefully and keep the laptop open with "
                      "the app running while you speak."))
    story.append(PageBreak())

    # ==================================================================
    # PART 1
    # ==================================================================
    story.append(title("Part 1  -  The project in simple words"))

    story.append(heading("1.1  What are we building?"))
    story.append(body(
        "We are building a system that looks at the details of a house - how big "
        "it is, how good the quality is, which locality it is in, how old it is - "
        "and tells us the price it should sell for."))
    story.append(body(
        "Today a property dealer does this from experience. Two dealers give two "
        "different prices, and nobody can explain how they reached that number. "
        "Our system looks at 1460 houses that were actually sold, learns the "
        "pattern from them, and gives one price in less than a second. It can "
        "also tell us which factors mattered the most."))

    story.append(heading("1.2  What is machine learning here?"))
    story.append(body(
        "In normal programming we write the rules ourselves. For example: "
        "<i>if area is more than 2000 square feet, add 50,000 to the price</i>. "
        "Writing hundreds of such rules by hand is impossible and they would all "
        "be guesses."))
    story.append(body(
        "In machine learning we do the opposite. We give the computer many "
        "examples - the details of a house AND the price it actually sold for - "
        "and the computer finds the rules by itself. That process is called "
        "<b>training</b>. The trained rules together are called a <b>model</b>."))
    story.append(note("<b>One line to remember:</b> normal programming = we give the "
                      "rules and get answers. Machine learning = we give the answers "
                      "(examples) and the computer builds the rules."))

    story.append(heading("1.3  Regression or Classification?"))
    story.append(data_table([
        ["Question", "Type of problem", "Example"],
        ["What is the price of this house?", "Regression (a number)", "Our project"],
        ["Will this house sell or not?", "Classification (a category)", "Yes / No"],
        ["What will be tomorrow's temperature?", "Regression", "31.4 degrees"],
        ["Is this email spam?", "Classification", "Spam / Not spam"],
    ], [6 * cm, 5.5 * cm, 5.5 * cm]))
    story.append(body(
        "Our answer is a price, which is a number, so this is a "
        "<b>Regression</b> problem. That is why we use models with the word "
        "<i>Regressor</i> in their name and scores like R2 and RMSE instead of "
        "accuracy percentage of correct answers."))

    story.append(heading("1.4  The 12 steps we followed"))
    story.append(body(
        "Every real machine learning project follows roughly the same road. "
        "Our Streamlit app has one page for almost every step, so the app itself "
        "is the presentation."))
    story.append(data_table([
        ["#", "Step", "What happens", "Where to see it"],
        ["1", "Problem", "Decide what to predict", "App page 1"],
        ["2", "Dataset", "Collect and understand the data", "App page 2"],
        ["3", "EDA", "Draw charts to understand patterns", "App page 3"],
        ["4", "Preprocessing", "Clean the data, fill gaps, encode text", "App page 4"],
        ["5", "Feature Engineering", "Create new useful columns", "App page 5"],
        ["6", "Multiple Models", "Train 6 different algorithms", "App page 6"],
        ["7", "Hyperparameter Tuning", "Find the best settings of each model", "App page 6"],
        ["8", "Evaluation", "Compare the models with scores", "App page 7"],
        ["9", "Pickle Files", "Save the trained models to disk", "models/ folder"],
        ["10", "Application Code", "Build the Streamlit app", "app.py"],
        ["11", "Deployment", "Put the app online", "App page 10"],
        ["12", "Prediction System", "Enter a house, get the price", "App page 8 and 9"],
    ], [1 * cm, 4.2 * cm, 7.6 * cm, 4.2 * cm]))
    story.append(PageBreak())

    # ==================================================================
    # PART 2
    # ==================================================================
    story.append(title("Part 2  -  The data"))

    story.append(heading("2.1  Where did the data come from?"))
    story.append(body(
        "The dataset is the well known <b>House Prices - Advanced Regression "
        "Techniques</b> competition from Kaggle. It contains 1460 houses that "
        "were really sold in the city of Ames, Iowa, USA between 2006 and 2010. "
        "Each house is described by 79 property features plus an Id and the "
        "final SalePrice, so 81 columns in total."))
    story.append(body(
        "The file is stored in the project at <b>data/train.csv</b>. The meaning "
        "of every column is written in <b>data/data_description.txt</b>."))

    story.append(heading("2.2  What does the data look like?"))
    story.append(data_table([
        ["Fact", "Value"],
        ["Number of houses (rows)", "1460"],
        ["Number of columns", "81"],
        ["Cheapest house", "34,900 dollars"],
        ["Costliest house", "755,000 dollars"],
        ["Average price", "180,921 dollars"],
        ["Middle price (median)", "163,000 dollars"],
        ["Columns having missing values", "19"],
        ["Worst columns (almost empty)", "PoolQC, MiscFeature, Alley, Fence"],
    ], [8 * cm, 9 * cm]))
    story.append(body(
        "The average is higher than the median. That single fact tells us the "
        "data is <b>skewed</b>: most houses are affordable and a few very "
        "expensive ones pull the average up. We fix this with a log transform, "
        "explained in Part 4."))

    story.append(heading("2.3  Which columns do we actually use?"))
    story.append(body(
        "Asking a user to type 80 values is not practical, and many columns are "
        "almost empty. So we selected 22 columns that carry the most information "
        "about the price."))

    story.append(subheading("15 numeric columns"))
    story.append(data_table([
        ["Column", "Meaning"],
        ["OverallQual", "Overall quality of material and finish, 1 to 10"],
        ["GrLivArea", "Living area above the ground, square feet"],
        ["TotalBsmtSF", "Total basement area"],
        ["1stFlrSF / 2ndFlrSF", "First and second floor area"],
        ["GarageCars / GarageArea", "Garage capacity and size"],
        ["YearBuilt / YearRemodAdd", "Construction year and remodel year"],
        ["FullBath / HalfBath", "Number of bathrooms"],
        ["TotRmsAbvGrd", "Total rooms above the ground"],
        ["Fireplaces", "Number of fireplaces"],
        ["LotArea", "Total plot size"],
        ["YrSold", "Year the house was sold"],
    ], [5.5 * cm, 11.5 * cm]))

    story.append(subheading("7 text columns"))
    story.append(data_table([
        ["Column", "Meaning"],
        ["Neighborhood", "Locality inside Ames city, 25 possible values"],
        ["HouseStyle", "1 storey, 2 storey, split level and so on"],
        ["ExterQual", "Quality of the outside material"],
        ["KitchenQual", "Kitchen quality"],
        ["BsmtQual", "Basement height and quality"],
        ["CentralAir", "Central air conditioning, Y or N"],
        ["GarageType", "Attached, detached, built in and so on"],
    ], [5.5 * cm, 11.5 * cm]))
    story.append(caption("Quality codes: Ex = Excellent, Gd = Good, TA = Typical or "
                         "Average, Fa = Fair, Po = Poor."))
    story.append(PageBreak())

    # ==================================================================
    # PART 3
    # ==================================================================
    story.append(title("Part 3  -  The code, file by file"))
    story.append(body(
        "The project is split into small files so that each file does one job "
        "only. That way anybody can open one file and understand it without "
        "reading the whole project."))

    story.append(code_block(
        "TrainingProject/\n"
        "|-- app.py                       the Streamlit application (10 pages)\n"
        "|-- train_models.py              run this to train and save models\n"
        "|-- requirements.txt             list of libraries\n"
        "|-- src/\n"
        "|   |-- config.py                every setting in one place\n"
        "|   |-- data_loader.py           read csv and excel files\n"
        "|   |-- preprocessing.py         cleaning and the sklearn pipeline\n"
        "|   |-- feature_engineering.py   create the 8 new columns\n"
        "|   |-- models.py                the 6 models and tuning grids\n"
        "|   |-- evaluation.py            R2, RMSE, MAE, MAPE\n"
        "|-- data/       train.csv, test.csv, sample_houses.xlsx\n"
        "|-- models/     the saved .pkl files\n"
        "|-- history/    prediction_history.csv\n"
        "|-- docs/       this pdf"))

    story.append(heading("3.1  src/config.py  -  the settings file"))
    story.append(body(
        "This file holds every path, every feature name and every number that "
        "the project needs. Nothing else in the project writes a file path or a "
        "column name directly. If tomorrow we want to add one more feature, we "
        "change this one file and the whole project follows."))
    story.append(code_block(
        'TARGET = "SalePrice"        # the column we predict\n'
        "RANDOM_STATE = 42           # fixed so results never change\n"
        "TEST_SIZE = 0.2             # 20 percent kept for testing\n"
        "CV_FOLDS = 5                # cross validation folds\n\n"
        'NUMERIC_FEATURES = ["OverallQual", "GrLivArea", ...]\n'
        'CATEGORICAL_FEATURES = ["Neighborhood", "KitchenQual", ...]'))
    story.append(note("<b>Why RANDOM_STATE = 42?</b> Splitting data and building "
                      "trees involve random choices. Fixing the random number keeps "
                      "the result identical every time we run the script, so the "
                      "team always sees the same numbers. 42 is just a habit among "
                      "programmers, any number works."))

    story.append(heading("3.2  src/data_loader.py  -  reading files"))
    story.append(body(
        "Small helpers that bring data into the project. It can read the default "
        "Kaggle csv, or a csv or Excel file uploaded by the user in the app. It "
        "also builds the small tables shown on the Dataset page: basic "
        "information, the missing value report and the column type list."))

    story.append(heading("3.3  src/preprocessing.py  -  cleaning"))
    story.append(body(
        "A model cannot read text, cannot handle empty cells, and gets confused "
        "when one column is in the thousands while another is between 1 and 10. "
        "This file solves all three problems."))
    story.append(Spacer(1, 0.2 * cm))
    story.extend(bullets([
        "<b>clean_dataset()</b> removes duplicate rows, rows without a price, "
        "and 2 outlier houses that are very large but were sold very cheap.",
        "<b>build_preprocessor()</b> fills missing numbers with the median, fills "
        "missing text with the word Missing, one hot encodes the text and scales "
        "the numbers.",
        "<b>build_model_pipeline()</b> joins the preprocessor and the model into "
        "one object and adds the log transform of the price.",
    ]))
    story.append(code_block(
        "numeric_pipeline = Pipeline([\n"
        '    ("fill_missing", SimpleImputer(strategy="median")),\n'
        '    ("scale", StandardScaler()),\n'
        "])\n\n"
        "categorical_pipeline = Pipeline([\n"
        '    ("fill_missing", SimpleImputer(strategy="constant", fill_value="Missing")),\n'
        '    ("one_hot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),\n'
        "])\n\n"
        "preprocessor = ColumnTransformer([\n"
        '    ("numeric", numeric_pipeline, MODEL_NUMERIC_FEATURES),\n'
        '    ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),\n'
        "])"))

    story.append(heading("3.4  src/feature_engineering.py  -  new columns"))
    story.append(body(
        "Here we use our own common sense to help the model. The csv gives "
        "basement area, first floor area and second floor area separately, but a "
        "buyer thinks about the total area. So we create that column ourselves. "
        "We create 8 such columns."))
    story.append(data_table([
        ["New column", "Formula", "Why it helps"],
        ["TotalSF", "basement + 1st floor + 2nd floor", "Total size of the house"],
        ["TotalBath", "FullBath + 0.5 x HalfBath", "All bathrooms in one number"],
        ["HouseAge", "YrSold - YearBuilt", "Older houses are usually cheaper"],
        ["RemodAge", "YrSold - YearRemodAdd", "A fresh remodel raises the price"],
        ["IsRemodelled", "1 if ever remodelled", "Simple yes or no flag"],
        ["HasGarage", "1 if garage area is not 0", "Simple yes or no flag"],
        ["HasFireplace", "1 if fireplaces is not 0", "Simple yes or no flag"],
        ["QualityArea", "OverallQual x GrLivArea", "Size and quality together"],
    ], [3.6 * cm, 6.4 * cm, 7 * cm]))
    story.append(note("<b>This step is the real skill in machine learning.</b> "
                      "QualityArea and TotalSF turned out to be the two strongest "
                      "features in the final model - stronger than any original "
                      "column of the dataset."))

    story.append(heading("3.5  src/models.py  -  the six models"))
    story.append(data_table([
        ["Model", "How it works in one line"],
        ["Linear Regression", "Draws the best straight line through the data"],
        ["Ridge Regression", "Linear regression with a brake on large coefficients"],
        ["Lasso Regression", "Like Ridge, but can drop useless features completely"],
        ["Decision Tree", "Asks yes or no questions one after another, like a flow chart"],
        ["Random Forest", "Many trees vote together, so one bad tree cannot spoil it"],
        ["Gradient Boosting", "Trees built one by one, each fixes the previous mistakes"],
    ], [4.5 * cm, 12.5 * cm]))
    story.append(body(
        "This file also holds the list of settings we want GridSearchCV to try "
        "for each model, for example 200 or 400 trees, depth 10 or 20 or "
        "unlimited."))

    story.append(heading("3.6  src/evaluation.py  -  the scores"))
    story.append(body(
        "Calculates R2, RMSE, MAE and MAPE, builds the comparison table sorted "
        "by accuracy, and pulls the feature importance out of a trained model so "
        "the app can draw the importance chart."))

    story.append(heading("3.7  train_models.py  -  the training script"))
    story.append(body(
        "This is the file that actually does the machine learning. You run it "
        "once from the terminal and it prints every step on screen."))
    story.append(code_block(
        "python train_models.py\n\n"
        "STEP 1 : LOADING DATA            1460 rows, 81 columns\n"
        "STEP 2 : PREPROCESSING           removed 2 outliers\n"
        "STEP 3 : FEATURE ENGINEERING     8 new columns created\n"
        "STEP 4 : TRAIN / TEST SPLIT      1166 train rows, 292 test rows\n"
        "STEP 5 : TRAINING AND TUNING     6 models with GridSearchCV\n"
        "STEP 7 : SAVING PICKLE FILES     models/model_*.pkl\n"
        "STEP 8 : SAVING THE BEST MODEL   models/best_model.pkl"))
    story.append(body(
        "The heart of the script is these few lines, repeated for every model:"))
    story.append(code_block(
        "pipeline = preprocessing.build_model_pipeline(model)\n\n"
        "search = GridSearchCV(\n"
        "    estimator=pipeline,\n"
        "    param_grid=all_grids[model_name],\n"
        "    cv=5,                 # 5 fold cross validation\n"
        '    scoring="r2",         # we want the highest R2\n'
        "    n_jobs=-1,            # use all cpu cores\n"
        ")\n"
        "search.fit(X_train, y_train)\n\n"
        "best_model = search.best_estimator_\n"
        'joblib.dump(best_model, "models/best_model.pkl")'))

    story.append(heading("3.8  app.py  -  the Streamlit application"))
    story.append(body(
        "One page per step of the project. The sidebar has the menu, and each "
        "page is a simple Python function. app.py never trains anything - it "
        "only loads the .pkl files that train_models.py created. That is why the "
        "app opens instantly."))
    story.append(data_table([
        ["Function in app.py", "What it draws"],
        ["page_problem_statement()", "Page 1, the problem and the 12 steps"],
        ["page_dataset()", "Page 2, data preview and the file upload box"],
        ["page_eda()", "Page 3, all the charts"],
        ["page_preprocessing()", "Page 4, cleaning steps and before/after charts"],
        ["page_feature_engineering()", "Page 5, the 8 new columns"],
        ["page_models()", "Page 6, the 6 models and their best settings"],
        ["page_evaluation()", "Page 7, score table and feature importance"],
        ["page_prediction()", "Page 8, the form, the result, bulk prediction"],
        ["page_history()", "Page 9, all saved predictions"],
        ["page_project_flow()", "Page 10, the journey and deployment"],
    ], [6 * cm, 11 * cm]))
    story.append(note("<b>Important detail.</b> Streamlit runs the whole file again "
                      "on every single click. That is why the loading functions are "
                      "marked with @st.cache_data and @st.cache_resource - it tells "
                      "Streamlit to remember the result instead of reading the csv "
                      "and the models again and again."))
    story.append(PageBreak())

    # ==================================================================
    # PART 4
    # ==================================================================
    story.append(title("Part 4  -  Machine learning words in simple English"))
    story.append(body(
        "These are all the technical words used in the project. Read this part "
        "once and nothing in the code will feel unfamiliar."))

    story.append(heading("4.1  Train and test split"))
    story.append(body(
        "We keep 80 percent of the houses to teach the model, and hide the "
        "remaining 20 percent. After training we ask the model to predict those "
        "hidden houses and compare with the real prices. It is exactly like "
        "studying from a textbook and then writing an exam with unseen "
        "questions. Testing on the same data used for training would be like "
        "giving an exam with the same questions the student already saw - the "
        "marks would be meaningless."))

    story.append(heading("4.2  Imputation (filling missing values)"))
    story.append(body(
        "Some cells are empty. A model cannot work with an empty cell, so we "
        "fill them. For numbers we use the <b>median</b> (the middle value) "
        "because it is not disturbed by a few very expensive houses. For text we "
        "put the word <b>Missing</b>, which becomes a valid category of its own."))

    story.append(heading("4.3  One hot encoding"))
    story.append(body(
        "A model can only do maths, so it cannot read the word Gd. We convert "
        "each text column into several 0/1 columns, one per category."))
    story.append(code_block(
        "Before                After one hot encoding\n"
        "KitchenQual           KitchenQual_Ex  KitchenQual_Gd  KitchenQual_TA\n"
        "Gd                    0               1               0\n"
        "TA                    0               0               1\n"
        "Ex                    1               0               0"))
    story.append(body(
        "We use the setting handle_unknown='ignore' so that if a user selects a "
        "category the model never saw during training, the app does not crash."))

    story.append(heading("4.4  Scaling"))
    story.append(body(
        "LotArea can be 215000 while OverallQual is only 1 to 10. Some models "
        "would then think LotArea is far more important simply because its "
        "numbers are bigger. <b>StandardScaler</b> rescales every column so they "
        "are all comparable. It does not change the meaning of the data, only "
        "the units."))

    story.append(heading("4.5  Log transform of the price"))
    story.append(body(
        "House prices are skewed - most houses are between 130,000 and 215,000 "
        "dollars but a few cross 500,000. Models learn badly from such a lopsided "
        "shape. Taking the logarithm squeezes the big values and the shape "
        "becomes a nice symmetric bell curve. After the model predicts, we "
        "convert the value back with the opposite operation."))
    story.append(note("In our code this is done automatically by "
                      "<b>TransformedTargetRegressor</b>, so the saved .pkl file "
                      "already returns a normal price. The app never has to remember "
                      "to convert anything back."))

    story.append(heading("4.6  Pipeline"))
    story.append(body(
        "A pipeline is a box that holds all the steps in the correct order: "
        "fill missing values, then encode, then scale, then the model. We save "
        "the whole box as one .pkl file."))
    story.append(body(
        "This solves the most common bug in machine learning projects - applying "
        "one treatment during training and a slightly different treatment during "
        "prediction. With a pipeline that is impossible, because both use the "
        "same box."))

    story.append(heading("4.7  Hyperparameter and GridSearchCV"))
    story.append(body(
        "A <b>parameter</b> is something the model learns by itself. A "
        "<b>hyperparameter</b> is a setting we must choose before training, for "
        "example how many trees a Random Forest should have. Nobody knows the "
        "best value in advance."))
    story.append(body(
        "<b>GridSearchCV</b> tries every value we list, scores each one properly, "
        "and keeps the winner. In our project it tried 12 combinations for "
        "Random Forest and 8 for Gradient Boosting."))

    story.append(heading("4.8  Cross validation"))
    story.append(body(
        "Instead of testing a setting on one split of the data, we split the "
        "training data into 5 parts, train on 4 and test on the one left out, "
        "and repeat it 5 times so every part gets tested once. The average of "
        "the 5 scores is far more trustworthy than a single score, because it "
        "cannot be luck."))

    story.append(heading("4.9  Overfitting"))
    story.append(body(
        "Overfitting means the model memorised the training data instead of "
        "learning the general pattern. It scores very high on data it has seen "
        "and poorly on new data - like a student who memorised the answers "
        "without understanding the subject."))
    story.append(body(
        "We catch it by comparing the training score with the test score. A "
        "small gap is healthy. In our project the plain Decision Tree showed the "
        "biggest gap, which is exactly why it finished last."))

    story.append(heading("4.10  The scores"))
    story.append(data_table([
        ["Score", "Meaning", "Good value"],
        ["R2 (we call it accuracy)",
         "How much of the price variation the model explains. 0.91 means 91 percent.",
         "Close to 1"],
        ["RMSE",
         "Average error in dollars, big mistakes are punished more heavily.",
         "As low as possible"],
        ["MAE",
         "Plain average error in dollars. Easiest one to explain to a business team.",
         "As low as possible"],
        ["MAPE",
         "The average error written as a percentage of the real price.",
         "Below 10 to 15 percent"],
    ], [4 * cm, 9.5 * cm, 3.5 * cm]))

    story.append(heading("4.11  Pickle file and joblib"))
    story.append(body(
        "Training takes time, so we do it only once and save the trained model "
        "into a file. That file is called a <b>pickle</b> file and ends with "
        "<b>.pkl</b>. The library <b>joblib</b> writes and reads it."))
    story.append(code_block(
        "# save after training\n"
        'joblib.dump(best_model, "models/best_model.pkl")\n\n'
        "# load inside the app\n"
        'model = joblib.load("models/best_model.pkl")\n'
        "price = model.predict(new_house)"))
    story.append(note("<b>Remember:</b> the pickle file contains the complete "
                      "pipeline - cleaning, encoding, scaling and the model. So the "
                      "app only has to hand over the raw values entered by the user."))
    story.append(PageBreak())

    # ==================================================================
    # PART 5
    # ==================================================================
    story.append(title("Part 5  -  Results"))

    story.append(heading("5.1  Final score of every model"))
    story.append(body(
        "All scores below are measured on the 292 test houses that no model ever "
        "saw during training."))
    story.append(data_table([
        ["Model", "Accuracy (R2)", "RMSE", "MAE", "MAPE", "Time"],
        ["Gradient Boosting  (winner)", "91.24 %", "$22,003", "$16,104", "10.28 %", "6.0 s"],
        ["Lasso Regression", "90.33 %", "$23,114", "$16,780", "10.49 %", "0.4 s"],
        ["Ridge Regression", "89.71 %", "$23,839", "$17,147", "10.71 %", "4.3 s"],
        ["Linear Regression", "89.51 %", "$24,077", "$17,297", "10.81 %", "2.9 s"],
        ["Random Forest", "89.39 %", "$24,212", "$16,967", "10.67 %", "18.1 s"],
        ["Decision Tree", "80.18 %", "$33,084", "$23,775", "14.80 %", "0.6 s"],
    ], [5.2 * cm, 2.6 * cm, 2.4 * cm, 2.4 * cm, 2.2 * cm, 2.2 * cm]))

    story.append(heading("5.2  How to read this table"))
    story.extend(bullets([
        "<b>Gradient Boosting wins.</b> It explains 91 percent of why one house "
        "costs more than another, and its typical error is about 16,100 dollars "
        "on an average price of 181,000 dollars.",
        "<b>One tree is weak, many trees are strong.</b> A single Decision Tree "
        "scored only 80 percent. Random Forest and Gradient Boosting, which are "
        "made of hundreds of trees, are far ahead.",
        "<b>Simple models are surprisingly good.</b> Lasso is only 1 percent "
        "behind the winner and trains 15 times faster. Always try a simple model "
        "first - it may be good enough.",
        "<b>Slow does not mean better.</b> Random Forest took the longest and "
        "still finished fifth.",
    ]))

    story.append(heading("5.3  Which factors decide the price?"))
    story.append(body(
        "The trained model can tell us how much it used each column. This is the "
        "most useful output for a business team."))
    story.append(data_table([
        ["Rank", "Feature", "Importance", "Comment"],
        ["1", "QualityArea", "38 %", "Our own engineered feature"],
        ["2", "TotalSF", "22 %", "Also engineered by us"],
        ["3", "OverallQual", "13 %", "Overall quality rating"],
        ["4", "HouseAge", "7 %", "Also engineered by us"],
        ["5", "GarageCars", "3 %", "Garage capacity"],
    ], [1.8 * cm, 4.7 * cm, 3 * cm, 7.5 * cm]))
    story.append(note("<b>The big lesson of this project.</b> Three of the top four "
                      "features did not exist in the original file - we created them "
                      "ourselves in feature engineering. Good features beat fancy "
                      "algorithms."))

    story.append(heading("5.4  Is the result good enough?"))
    story.append(body(
        "An average error near 10 percent on a market where prices go from "
        "35,000 to 755,000 dollars is a genuinely usable result. It is good "
        "enough to give a buyer a fair starting range, or to flag a listing that "
        "looks strangely overpriced. It is not good enough to be the final legal "
        "valuation of a property, and it should never be used that way."))
    story.append(PageBreak())

    # ==================================================================
    # PART 6
    # ==================================================================
    story.append(title("Part 6  -  How to run and deploy"))

    story.append(heading("6.1  Setting up on a new laptop"))
    story.append(code_block(
        "# 1. go inside the project folder\n"
        'cd "TrainingProject"\n\n'
        "# 2. install the libraries (only the first time)\n"
        "pip install -r requirements.txt\n\n"
        "# 3. train the models (only the first time, about 1 minute)\n"
        "python train_models.py\n\n"
        "# 4. start the app\n"
        "streamlit run app.py"))
    story.append(body(
        "The browser opens at http://localhost:8501 automatically. To stop the "
        "app, press Ctrl and C in the terminal."))

    story.append(heading("6.2  If the project has a venv folder"))
    story.append(code_block(
        "venv\\Scripts\\activate          # Windows\n"
        "source venv/bin/activate       # Mac or Linux\n"
        "pip install -r requirements.txt\n"
        "streamlit run app.py"))

    story.append(heading("6.3  Deploying it for free"))
    story.append(body(
        "<b>Streamlit Community Cloud</b> is the easiest way to give everyone a "
        "link they can open from any browser."))
    story.append(data_table([
        ["Step", "What to do"],
        ["1", "Push the whole project folder to a public GitHub repository"],
        ["2", "Open share.streamlit.io and sign in with the GitHub account"],
        ["3", "Click New app, select the repository and the branch"],
        ["4", "Set the main file path to app.py and click Deploy"],
        ["5", "Wait about 2 minutes and share the link"],
    ], [1.8 * cm, 15.2 * cm]))
    story.append(note("<b>Three things people forget.</b> (1) Push the models/*.pkl "
                      "files as well, otherwise the app has no model to load. "
                      "(2) Push data/train.csv too. (3) Keep requirements.txt "
                      "updated, because the cloud installs exactly from that file."))

    story.append(heading("6.4  When should we retrain the model?"))
    story.extend(bullets([
        "New sale data has arrived and we want the model to learn from it",
        "Property prices in the market have moved a lot since the last training",
        "The predictions start looking wrong compared to real deals",
        "We added or removed a feature in config.py",
    ]))
    story.append(body(
        "Retraining is a single command - <b>python train_models.py</b>. It "
        "replaces all the .pkl files. Restart the Streamlit app afterwards so it "
        "loads the new files."))
    story.append(PageBreak())

    # ==================================================================
    # PART 7
    # ==================================================================
    story.append(title("Part 7  -  How to train the team"))
    story.append(body(
        "This part is written for the person who will conduct the session. "
        "Follow it line by line and the session will run smoothly even if it is "
        "your first time teaching."))

    story.append(heading("7.1  Before the session"))
    story.extend(bullets([
        "Run <b>python train_models.py</b> once, so the models are ready and "
        "the app does not show any error.",
        "Run <b>streamlit run app.py</b> and keep the browser open on Page 1.",
        "Make 2 or 3 predictions beforehand so the History page is not empty "
        "when you reach it.",
        "Keep <b>data/sample_houses.xlsx</b> ready on the desktop for the upload demo.",
        "Print or share this PDF with everyone one day earlier.",
        "Keep a second window with the code (VS Code) open next to the browser.",
    ]))

    story.append(heading("7.2  A 90 minute session plan"))
    story.append(data_table([
        ["Time", "Topic", "What you do on screen"],
        ["0 - 10 min", "Why this project",
         "Ask the team how a property dealer decides a price today. Show App Page 1."],
        ["10 - 20 min", "The data",
         "App Page 2. Show the preview, the 81 columns and the missing value chart."],
        ["20 - 35 min", "EDA",
         "App Page 3. Show the skewed price, the correlation chart and Neighborhood box plot."],
        ["35 - 45 min", "Preprocessing",
         "App Page 4. Show the before and after outlier charts and the one hot encoding example."],
        ["45 - 55 min", "Feature Engineering",
         "App Page 5. Show the 8 new columns and their correlation. This is the highlight."],
        ["55 - 70 min", "Models and Tuning",
         "App Page 6. Open each model box. Explain GridSearchCV and cross validation."],
        ["70 - 80 min", "Evaluation",
         "App Page 7. Show the score table, the overfitting table and feature importance."],
        ["80 - 90 min", "Live prediction",
         "App Page 8 and 9. Predict a house, change one input, predict again, show History."],
    ], [2.6 * cm, 3.6 * cm, 10.8 * cm]))

    story.append(heading("7.3  The live demo script"))
    story.append(body(
        "This is the moment that convinces everybody. Do it slowly."))
    story.append(data_table([
        ["Step", "Action", "What to say"],
        ["1", "Open Page 8, keep the default model",
         "This model is the winner, it is 91 percent accurate."],
        ["2", "Press Predict without changing anything",
         "An average house of this city costs about this much."],
        ["3", "Change Overall Quality from 6 to 9, predict again",
         "Only the quality changed and look how much the price jumped."],
        ["4", "Change Neighborhood to NridgHt, predict again",
         "Same house, better locality, higher price. The model learnt this from real sales."],
        ["5", "Change Living Area to 2500, predict again",
         "Size matters, but notice quality moved the price even more."],
        ["6", "Open the expander at the bottom",
         "These are the 8 columns the app created from your inputs before predicting."],
        ["7", "Go to Page 9 History",
         "Every prediction is saved automatically and can be downloaded as csv."],
        ["8", "Back to Page 8, tab Many Houses, upload sample_houses.xlsx",
         "The same model can price a whole Excel file in one click."],
    ], [1.5 * cm, 6.5 * cm, 9 * cm]))

    story.append(heading("7.4  Small exercises for the team"))
    story.append(body(
        "Give these after the session. They take 10 to 20 minutes each and they "
        "force people to actually open the code."))
    story.append(data_table([
        ["Level", "Exercise"],
        ["Easy", "Predict your own house and check whether the price feels right."],
        ["Easy", "Compare the same house on all 6 models and note the difference."],
        ["Easy", "Find the neighborhood with the highest average price on App Page 3."],
        ["Medium", "Open src/config.py and change TEST_SIZE to 0.3. Retrain. Did the accuracy change?"],
        ["Medium", "Add one more value to the Ridge alpha list in src/models.py and retrain."],
        ["Medium", "Create your own Excel file of 5 houses and run a bulk prediction."],
        ["Hard", "Add a new engineered feature in feature_engineering.py and see if accuracy improves."],
        ["Hard", "Add a new model, for example KNeighborsRegressor, in src/models.py."],
    ], [2.4 * cm, 14.6 * cm]))

    story.append(heading("7.5  Rules for a good session"))
    story.extend(bullets([
        "Show the app first, the code later. People understand code faster once "
        "they have seen what it produces.",
        "Never read the code line by line. Explain what a file does, then show "
        "the 5 lines that matter.",
        "Use the property dealer comparison whenever somebody looks lost.",
        "Say the number, not only the percentage. <i>The model is wrong by about "
        "16,000 dollars on average</i> lands better than <i>MAE is 16104</i>.",
        "Let one person from the team come and enter a house themselves.",
        "Finish with the feature importance chart. It proves that the thinking we "
        "did in feature engineering is what actually won.",
    ]))
    story.append(PageBreak())

    # ==================================================================
    # PART 8
    # ==================================================================
    story.append(title("Part 8  -  Questions the team will ask"))

    questions = [
        ("Why is the accuracy 91 percent and not 100 percent?",
         "Because price also depends on things that are not in the data - how "
         "urgently the owner wanted to sell, how good a negotiator the buyer was, "
         "the mood of the market that month. No model can predict those. 91 "
         "percent on real property data is a strong result."),
        ("Why did we build 6 models instead of just one?",
         "Because nobody can tell in advance which model suits a dataset. It is "
         "cheap to train 6 and let the scores decide. It also gives us a "
         "comparison to show, instead of asking people to trust one number."),
        ("What is the difference between Random Forest and Gradient Boosting?",
         "Random Forest builds many trees independently and lets them vote. "
         "Gradient Boosting builds trees one after another, and every new tree "
         "concentrates on the mistakes made by the previous ones. Boosting is "
         "usually more accurate, bagging is harder to overfit."),
        ("Why do we take the log of the price?",
         "Because a few very expensive houses make the data lopsided. The log "
         "squeezes them and the shape becomes a balanced bell curve, which every "
         "model learns better. We convert the answer back automatically."),
        ("Can we use this model for houses in India?",
         "No. It learnt from houses sold in one American city between 2006 and "
         "2010. The method is fully reusable, but the model has to be retrained "
         "on local data before it means anything here."),
        ("What happens if a user enters something impossible?",
         "The form has minimum and maximum limits on every field, so absurd "
         "values cannot be entered. If an unknown text category still arrives, "
         "the encoder is set to ignore it instead of crashing."),
        ("Why is there a train.csv and a test.csv?",
         "That is how Kaggle ships the competition. train.csv has the prices and "
         "we use it. test.csv has no prices - it was meant for submitting answers "
         "to the competition, so we do not use it for scoring."),
        ("Where is the model actually stored?",
         "In the models folder as .pkl files. best_model.pkl is the winner. Each "
         "file contains the complete pipeline, not just the algorithm."),
        ("Do we need to retrain every time the app starts?",
         "No, and that is the whole point of the pickle file. Training happens "
         "once in train_models.py, the app only loads the finished file, which "
         "takes a fraction of a second."),
        ("How do we improve the accuracy further?",
         "Use more of the 81 columns, create more engineered features, try "
         "XGBoost or LightGBM, and combine the best models together. But always "
         "check the test score, not the training score."),
    ]

    for question, answer in questions:
        story.append(KeepTogether([
            subheading(question),
            body(answer),
        ]))

    story.append(PageBreak())

    # ==================================================================
    # PART 9
    # ==================================================================
    story.append(title("Part 9  -  Glossary"))
    story.append(body("Keep this page open during the session."))
    story.append(data_table([
        ["Word", "Simple meaning"],
        ["Feature", "One input column, for example GrLivArea"],
        ["Target", "The column we want to predict, here SalePrice"],
        ["Model", "The set of rules the computer learnt from the examples"],
        ["Training", "The process of learning those rules from data"],
        ["Regression", "A problem whose answer is a number"],
        ["Classification", "A problem whose answer is a category"],
        ["Train / test split", "Keeping some data hidden to check the model honestly"],
        ["Imputation", "Filling the empty cells"],
        ["Encoding", "Converting text into numbers"],
        ["Scaling", "Bringing all columns to a comparable range"],
        ["Pipeline", "One box holding all the steps in the right order"],
        ["Hyperparameter", "A setting we choose before training"],
        ["GridSearchCV", "A tool that tries all the settings and keeps the best"],
        ["Cross validation", "Testing on 5 different splits and averaging the score"],
        ["Overfitting", "Memorising the training data instead of learning the pattern"],
        ["R2", "How much of the price variation the model explains, 0 to 1"],
        ["RMSE", "Average error in dollars, punishing big mistakes more"],
        ["MAE", "Plain average error in dollars"],
        ["MAPE", "Average error as a percentage"],
        ["Pickle / .pkl", "The file in which a trained model is saved"],
        ["joblib", "The library that writes and reads the .pkl file"],
        ["Streamlit", "The library that turns Python code into a web app"],
        ["Deployment", "Putting the app on a server so others can use it"],
    ], [4.5 * cm, 12.5 * cm]))

    story.append(Spacer(1, 0.8 * cm))
    story.append(note("<b>The one sentence summary of this whole project.</b> "
                      "We cleaned real sale data, invented 8 smarter columns from "
                      "it, trained and tuned 6 models, kept the best one in a pickle "
                      "file, and wrapped it in a Streamlit app so that anybody in "
                      "the team can price a house in one click."))

    return story


# ----------------------------------------------------------------------
# BUILD THE PDF
# ----------------------------------------------------------------------
def main():
    document = SimpleDocTemplate(
        str(OUTPUT_FILE),
        pagesize=A4,
        leftMargin=2 * cm, rightMargin=2 * cm,
        topMargin=1.8 * cm, bottomMargin=2 * cm,
        title="House Price Prediction System - Project Guide and Team Training Handbook",
        author="Data Science Team",
    )
    document.build(build_story(), onFirstPage=page_decorations,
                   onLaterPages=page_decorations)
    print(f"PDF created: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
