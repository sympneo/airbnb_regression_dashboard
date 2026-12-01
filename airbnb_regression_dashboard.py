# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "altair>=6.3.0",
#     "numpy>=2.5.5",
#     "openpyxl>=3.1.5",
#     "pandas>=3.1.2",
#     "pingouin>=0.7.0",
# ]
# ///
import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import pandas as pd
    import altair as alt
    import numpy as np
    import pingouin as pg

    return alt, mo, np, pd, pg


@app.cell
def _(pd):
    base_url = "https://docs.google.com/spreadsheets/d/"
    doc_id = "1ecopK6oyyb4d_7-QLrCr8YlgFrCetHU7-VQfnYej7JY/"
    format_doc = "export/format=excel"

    url = base_url + doc_id + format_doc

    excel_file = pd.ExcelFile(url)
    return (excel_file,)


@app.cell
def _(excel_file, pd):
    dfs = []

    for sheet in excel_file.sheet_names:
        _df = excel_file.parse(sheet)
        _df["city"] = sheet.split("_")[0]
        _df["type_of_day"] = sheet.split("_")[1]
        dfs.append(_df)

    df = pd.concat(dfs, ignore_index=True)
    return (df,)


@app.cell
def _(mo):
    header_view = mo.md(
        """
        # Group 6 · Airbnb prices and gentrification in ten European cities
        **European Commission · Sustainable Cities Unit** · Contributors: Vamja Rajan, Anu Ponna, Niels Löckmann

        About 51,700 Airbnb offers (weekdays and weekends) in ten cities. A multiple linear regression on the log price
        shows what makes a listing more expensive and whether the prices fit the gentrification debate.

        **How to read the numbers:** each effect is a price difference in percent for an otherwise identical listing,
        compared with an entire home in Amsterdam, on a weekday, from a host with one listing.
        Prices are for two nights for two guests, not rents.
        """
    )
    header_view


@app.cell
def _(df, mo, pd):
    dataset_overview = pd.DataFrame({
        "column": df.columns,
        "data_type": df.dtypes.astype(str).values,
        "missing_values": df.isna().sum().values,
        "unique_values": df.nunique().values
    })

    overview_view = mo.vstack([
        mo.md(f"### Dataset overview\nRows: **{df.shape[0]:,}** | Columns: **{df.shape[1]}**"),
        mo.ui.table(dataset_overview, selection=None),
        mo.md("### First five rows"),
        mo.ui.table(df.head(), selection=None)
    ])
    return (overview_view,)


@app.cell
def _(df, np):
    df_cleaned = df.copy()

    df_cleaned["log_price"] = np.log(df_cleaned["realSum"])

    df_cleaned["host_is_superhost"] = (
        df_cleaned["host_is_superhost"].astype(int)
    )

    cols_to_drop = [
        "Unnamed: 0",
        "room_shared",
        "room_private",
        "attr_index",
        "rest_index",
        "lng",
        "lat"
    ]

    df_cleaned = df_cleaned.drop(columns=cols_to_drop)
    return (df_cleaned,)


@app.cell
def _(df_cleaned, mo, np):
    #Correlation Analysis
    exclude_for_corr = ["log_price", "realSum"]

    num_predictors = [
        column
        for column in df_cleaned.select_dtypes(include=[np.number]).columns
        if column not in exclude_for_corr
    ]

    corr_matrix = df_cleaned[num_predictors].corr()

    high_corr = (
        corr_matrix
        .where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        .stack()
        .reset_index()
    )

    high_corr.columns = ["Variable 1", "Variable 2", "Correlation"]

    high_corr = (
        high_corr[high_corr["Correlation"].abs() > 0.5]
        .sort_values("Correlation", key=abs, ascending=False)
        .reset_index(drop=True)
    )

    correlation_view = mo.vstack([
        mo.md("### Correlation matrix"),
        mo.ui.table(corr_matrix.round(2), selection=None),
        mo.md("### Highly correlated predictors (|r| > 0.5)"),
        mo.ui.table(high_corr.round(3), selection=None)
    ])
    return (correlation_view,)


@app.cell
def _(df_cleaned, pd):
    #Prepare categorical variables and dummy variables
    df_model = df_cleaned.drop(columns=["cleanliness_rating"])

    df_model = pd.get_dummies(
        df_model,
        columns=["room_type", "city", "type_of_day"],
        drop_first=True,
        dtype=int
    )
    return (df_model,)


@app.cell
def _():
    # Model 1: Basic listing and location characteristics
    model_1_predictors = [
        "person_capacity",
        "dist",
        "metro_dist",
        "room_type_Private room",
        "room_type_Shared room"
    ]

    # Model 2: Add host, listing, city and day characteristics
    model_2_predictors = model_1_predictors + [
        "host_is_superhost",
        "multi",
        "biz",
        "city_athens",
        "city_barcelona",
        "city_berlin",
        "city_budapest",
        "city_lisbon",
        "city_london",
        "city_paris",
        "city_rome",
        "city_vienna",
        "type_of_day_weekends"
    ]

    # Model 3: Add further property and neighbourhood characteristics
    model_3_predictors = model_2_predictors + [
        "bedrooms",
        "guest_satisfaction_overall",
        "attr_index_norm",
        "rest_index_norm"
    ]
    return model_1_predictors, model_2_predictors, model_3_predictors


@app.cell
def _(
    df_model,
    mo,
    model_1_predictors,
    model_2_predictors,
    model_3_predictors,
    pg,
):
    # Define the target variable
    y = df_model["log_price"]

    # Fit the three regression models
    regression_1 = pg.linear_regression(
        df_model[model_1_predictors],
        y
    )

    regression_2 = pg.linear_regression(
        df_model[model_2_predictors],
        y
    )

    regression_3 = pg.linear_regression(
        df_model[model_3_predictors],
        y
    )

    regression_view = mo.vstack([
        mo.md("### Model 1 – Basic listing and location characteristics"),
        mo.ui.table(regression_1, selection=None),
        mo.md("### Model 2 – Adding host, city and day characteristics"),
        mo.ui.table(regression_2, selection=None),
        mo.md("### Model 3 – Adding property and neighbourhood characteristics"),
        mo.ui.table(regression_3, selection=None)
    ])
    return regression_1, regression_2, regression_3, regression_view


@app.cell
def _(
    mo,
    model_1_predictors,
    model_2_predictors,
    model_3_predictors,
    pd,
    regression_1,
    regression_2,
    regression_3,
):
    model_comparison = pd.DataFrame({
        "Model": ["Model 1", "Model 2", "Model 3"],
        "Number of predictors": [
            len(model_1_predictors),
            len(model_2_predictors),
            len(model_3_predictors)
        ],
        "R-squared": [
            regression_1.loc[0, "r2"],
            regression_2.loc[0, "r2"],
            regression_3.loc[0, "r2"]
        ],
        "Adjusted R-squared": [
            regression_1.loc[0, "adj_r2"],
            regression_2.loc[0, "adj_r2"],
            regression_3.loc[0, "adj_r2"]
        ]
    })

    comparison_view = mo.vstack([
        mo.md("### Regression model comparison"),
        mo.ui.table(model_comparison.round(4), selection=None)
    ])
    return (comparison_view,)


@app.cell
def _(df_cleaned, mo):
    room_filter = mo.ui.dropdown(
        options=["All room types"] + sorted(df_cleaned["room_type"].dropna().unique().tolist()),
        value="All room types",
        label="Filter listings by room type:",
    )
    return (room_filter,)


@app.cell
def _(df_cleaned, pd, room_filter):
    if room_filter.value == "All room types":
        filtered_clean = df_cleaned.copy()
    else:
        filtered_clean = df_cleaned[df_cleaned["room_type"] == room_filter.value].copy()

    cols_to_encode = ["city", "type_of_day"]
    if room_filter.value == "All room types":
        cols_to_encode.insert(0, "room_type")

    filtered_model_df = pd.get_dummies(
        filtered_clean.drop(columns=["cleanliness_rating", "bedrooms", "rest_index_norm"]),
        columns=cols_to_encode,
        drop_first=True,
        dtype=int,
    )

    # Pruned predictor sets (no duplicate/collinear bedrooms or rest_index_norm)
    pruned_m1 = ["person_capacity", "dist", "metro_dist"]
    if "room_type_Private room" in filtered_model_df.columns:
        pruned_m1 += ["room_type_Private room", "room_type_Shared room"]

    city_dummies_list = [c for c in filtered_model_df.columns if c.startswith("city_")]
    day_dummy_list = ["type_of_day_weekends"] if "type_of_day_weekends" in filtered_model_df.columns else []

    pruned_m2 = pruned_m1 + ["host_is_superhost", "multi", "biz"] + city_dummies_list + day_dummy_list
    pruned_m3 = pruned_m2 + ["attr_index_norm", "guest_satisfaction_overall"]
    return filtered_model_df, pruned_m1, pruned_m2, pruned_m3


@app.cell
def _(filtered_model_df, mo, np, pd, pg, pruned_m1, pruned_m2, pruned_m3):
    y_target = filtered_model_df["log_price"]

    fit_1 = pg.linear_regression(filtered_model_df[pruned_m1], y_target)
    fit_2 = pg.linear_regression(filtered_model_df[pruned_m2], y_target)
    fit_3 = pg.linear_regression(filtered_model_df[pruned_m3], y_target)

    effects_df = fit_3[fit_3["names"] != "Intercept"][["names", "coef", "pval"]].copy()
    effects_df["pct_change"] = (np.exp(effects_df["coef"]) - 1) * 100

    summary_r2 = pd.DataFrame({
        "Model": ["Pruned Model 1", "Pruned Model 2", "Pruned Model 3 (Final)"],
        "Predictors": [len(pruned_m1), len(pruned_m2), len(pruned_m3)],
        "R2": [fit_1.loc[0, "r2"], fit_2.loc[0, "r2"], fit_3.loc[0, "r2"]],
        "Adj_R2": [fit_1.loc[0, "adj_r2"], fit_2.loc[0, "adj_r2"], fit_3.loc[0, "adj_r2"]],
    })

    pruned_view = mo.vstack([
        mo.md("### Pruned model fit comparison"),
        mo.ui.table(summary_r2.round(4), selection=None),
        mo.md("### Final model effect sizes (% change in two-night price)"),
        mo.ui.table(effects_df.round({"coef": 4, "pct_change": 2, "pval": 4}), selection=None),
    ])
    return fit_3, pruned_view


@app.cell
def _(alt, filtered_model_df, fit_3, mo, np, pd, pruned_m3):
    X_final = np.column_stack([
        np.ones(len(filtered_model_df)),
        filtered_model_df[pruned_m3].to_numpy(),
    ])
    betas_final = fit_3["coef"].to_numpy()
    pred_log_price = X_final @ betas_final
    resid_vals = filtered_model_df["log_price"].to_numpy() - pred_log_price

    resid_df = pd.DataFrame({
        "predicted": pred_log_price,
        "residual": resid_vals,
    }).sample(n=min(5000, len(resid_vals)), random_state=42)

    resid_hist = (
        alt.Chart(resid_df)
        .mark_bar(color="#5e3c99")
        .encode(
            x=alt.X("residual:Q", bin=alt.Bin(maxbins=45), title="Residual (actual − predicted log price)"),
            y=alt.Y("count()", title="Listings"),
        )
        .properties(title="Residuals histogram", width=360, height=240)
    )

    resid_points = (
        alt.Chart(resid_df)
        .mark_circle(size=12, opacity=0.25, color="#5e3c99")
        .encode(
            x=alt.X("predicted:Q", title="Predicted log price", scale=alt.Scale(zero=False)),
            y=alt.Y("residual:Q", title="Residual"),
        )
    )

    # zero line
    zero_line = alt.Chart(pd.DataFrame({"residual": [0]})).mark_rule(color="#e66101", size=2).encode(y="residual:Q")

    resid_scatter = (resid_points + zero_line).properties(title="Residuals vs. predicted", width=360, height=240)

    residual_view = mo.vstack([
        mo.md(
            f"### Residual check (mean residual = **{np.mean(resid_vals):.4f}**, std = **{np.std(resid_vals):.3f}**)"
        ),
        mo.hstack([resid_hist, resid_scatter], gap=2),
    ])
    return (residual_view,)


@app.cell
def _(df_model, model_2_predictors, np, pg):
    # final model, all rooms
    final_predictors = model_2_predictors + ["attr_index_norm", "guest_satisfaction_overall"]
    final_model = pg.linear_regression(df_model[final_predictors], df_model["log_price"])

    # percent per unit
    final_effects = final_model.set_index("names")["coef"].drop("Intercept")
    final_effects = (np.exp(final_effects) - 1) * 100
    return final_effects, final_model, final_predictors


@app.cell
def _(df_model, final_model, np, pd, pg):
    # location variables
    _location = ["dist", "metro_dist", "attr_index_norm"]
    _coef = final_model.set_index("names").loc[_location, "coef"]

    # centre vs outskirts
    _centre = df_model["dist"] <= 1
    _outskirts = df_model["dist"] >= 5
    _difference = df_model.loc[_centre, _location].mean() - df_model.loc[_outskirts, _location].mean()
    centre_premium = (np.exp((_coef * _difference).sum()) - 1) * 100

    # entire homes
    _entire = 1 - df_model["room_type_Private room"] - df_model["room_type_Shared room"]
    entire_centre = _entire[_centre].mean() * 100
    entire_outskirts = _entire[_outskirts].mean() * 100

    # professional hosts
    biz_centre = df_model.loc[_centre, "biz"].mean() * 100
    biz_outskirts = df_model.loc[_outskirts, "biz"].mean() * 100

    # share by distance
    distance_bands = ["0–1 km", "1–2 km", "2–3 km", "3–5 km", "5+ km"]
    _band = pd.cut(df_model["dist"], bins=[0, 1, 2, 3, 5, np.inf], labels=distance_bands, include_lowest=True).rename("distance")
    entire_share = (_entire.groupby(_band, observed=True).mean() * 100).rename("entire_home").reset_index()

    # share model, within cities
    _cities = [column for column in df_model.columns if column.startswith("city_")]
    _share_model = pg.linear_regression(df_model[["dist"] + _cities], _entire)
    entire_per_km = _share_model.set_index("names").loc["dist", "coef"] * 100
    return (
        biz_centre,
        biz_outskirts,
        centre_premium,
        distance_bands,
        entire_centre,
        entire_outskirts,
        entire_per_km,
        entire_share,
    )


@app.cell
def _(
    alt,
    final_effects,
    final_model,
    fit_3,
    mo,
    np,
    pd,
    regression_1,
    regression_2,
    room_filter,
):
    # readable labels
    _labels = {
        "person_capacity": "One more guest",
        "dist": "1 km further from centre",
        "metro_dist": "1 km further from metro",
        "room_type_Private room": "Private room",
        "room_type_Shared room": "Shared room",
        "host_is_superhost": "Superhost",
        "multi": "Host with 2–4 listings",
        "biz": "Host with 5+ listings",
        "type_of_day_weekends": "Weekend",
        "attr_index_norm": "10 points more attractions",
        "guest_satisfaction_overall": "10 points better rating",
    }
    _steps = {"attr_index_norm": 10, "guest_satisfaction_overall": 10}

    # percent per step, 95% interval
    _effects = fit_3[fit_3["names"].isin(_labels)].copy()
    _step = _effects["names"].map(_steps).fillna(1)
    _effects["percent"] = (np.exp(_effects["coef"] * _step) - 1) * 100
    _effects["lower"] = (np.exp(_effects["CI2.5"] * _step) - 1) * 100
    _effects["upper"] = (np.exp(_effects["CI97.5"] * _step) - 1) * 100
    _effects["label"] = _effects["names"].map(_labels) + " (" + _effects["percent"].map("{:+.0f}%".format) + ")"

    _base = alt.Chart(_effects).encode(
        y=alt.Y("label:N", sort=alt.EncodingSortField("percent", order="descending"), title=None, axis=alt.Axis(labelLimit=300)),
        color=alt.when(alt.datum.percent > 0).then(alt.value("#e66101")).otherwise(alt.value("#5e3c99")),
    )
    _intervals = _base.mark_rule(strokeWidth=2).encode(x=alt.X("lower:Q", title="Price difference in %"), x2="upper:Q")
    _points = _base.mark_circle(size=70, opacity=1).encode(
        x="percent:Q",
        tooltip=[
            alt.Tooltip("label:N", title="Characteristic"),
            alt.Tooltip("lower:Q", title="95% interval from", format="+.1f"),
            alt.Tooltip("upper:Q", title="to", format="+.1f"),
        ],
    )

    # zero line
    _zero = alt.Chart(pd.DataFrame({"zero": [0]})).mark_rule(color="gray").encode(x="zero:Q")

    _chart = (_zero + _intervals + _points).properties(
        title=alt.Title(f"Effect on the price · {room_filter.value}", subtitle="Dot: estimate · line: 95% confidence interval"),
        width=420,
        height=300,
    )

    # city range
    _city_effects = final_effects.filter(like="city_")
    _closest = _city_effects.idxmax().removeprefix("city_").title()
    _cheapest = _city_effects.idxmin().removeprefix("city_").title()

    prices_view = mo.vstack([
        mo.md(
            f"""
            The **city** matters most: the same listing costs **{-_city_effects.max():.0f}%** ({_closest}) to **{-_city_effects.min():.0f}%** ({_cheapest}) less than in Amsterdam.
            Size, location and room type alone explain **{regression_1.loc[0, "r2"]:.0%}** of the price differences, with city, host and weekday **{regression_2.loc[0, "r2"]:.0%}**, the final model **{final_model.loc[0, "r2"]:.0%}**.
            """
        ),
        room_filter,
        _chart,
    ])
    return (prices_view,)


@app.cell
def _(
    alt,
    biz_centre,
    biz_outskirts,
    centre_premium,
    distance_bands,
    entire_centre,
    entire_outskirts,
    entire_per_km,
    entire_share,
    final_effects,
    mo,
):
    _share_chart = (
        alt.Chart(entire_share)
        .mark_bar(color="#5e3c99")
        .encode(
            x=alt.X("distance:N", sort=distance_bands, title="Distance to the city centre", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("entire_home:Q", title="Entire homes in %"),
            tooltip=[alt.Tooltip("distance:N", title="Distance"), alt.Tooltip("entire_home:Q", title="Entire homes in %", format=".1f")],
        )
        .properties(title="Share of entire homes", width=380, height=220)
    )

    patterns_view = mo.vstack([
        mo.md(
            f"""
            - **Central location:** an otherwise identical listing within 1 km of the centre costs about **{centre_premium:.0f}%** more than one 5 km or more away.
            - **Entire homes** (neither private nor shared room): **{entire_centre:.0f}%** of listings within 1 km of the centre, **{entire_outskirts:.0f}%** beyond 5 km. Within the same city, the share falls by about **{-entire_per_km:.1f} percentage points per km**.
            - **Professional hosts:** hosts with 5+ listings charge about **{final_effects['biz']:.0f}%** more than hosts with one listing. They offer **{biz_centre:.0f}%** of listings within 1 km of the centre, but only **{biz_outskirts:.0f}%** beyond 5 km.
            """
        ),
        _share_chart,
    ])
    return (patterns_view,)


@app.cell
def _(centre_premium, entire_centre, entire_outskirts, final_effects, mo):
    eff_lookup = final_effects.to_dict()
    priv_pct = eff_lookup["room_type_Private room"]
    biz_pct = eff_lookup["biz"]
    city_pct = final_effects.filter(like="city_").min()

    verdict_md = mo.md(
        f"""
        ## Verdict

        * **Supported:** central locations are more expensive (**+{centre_premium:.0f}%** for an otherwise identical listing within 1 km of the centre), entire homes are concentrated in the centre (**{entire_centre:.0f}%** of listings within 1 km, **{entire_outskirts:.0f}%** beyond 5 km), and hosts with more than four listings charge about **{biz_pct:.0f}%** more.
        * **Not supported:** that professional hosts charge far more. Their premium is small next to the city (up to **{city_pct:.0f}%** compared with Amsterdam) or the room type (**{priv_pct:.0f}%** for a private room).
        * **Cannot tell:** the price is a two-night stay for tourists, not a rent, and the data is one snapshot without residents. It cannot show rising rents or displacement.
        """
    )
    verdict_md


@app.cell
def _(
    comparison_view,
    correlation_view,
    df_cleaned,
    df_model,
    final_effects,
    final_model,
    final_predictors,
    mo,
    np,
    overview_view,
    pg,
    pruned_view,
    regression_3,
    regression_view,
    residual_view,
):
    # stability check
    _without_metro = [column for column in final_predictors if column != "metro_dist"]
    _metro_coef = pg.linear_regression(df_model[_without_metro], df_model["log_price"]).set_index("names")["coef"]
    _bedroom_coef = pg.linear_regression(df_model[final_predictors + ["bedrooms"]], df_model["log_price"]).set_index("names")["coef"]
    _dist_without_metro = (np.exp(_metro_coef["dist"]) - 1) * 100
    _guest_with_bedrooms = (np.exp(_bedroom_coef["person_capacity"]) - 1) * 100

    # attractions vs restaurants
    _within_city = (
        df_cleaned.groupby("city")[["attr_index_norm", "rest_index_norm"]]
        .apply(lambda city: city["attr_index_norm"].corr(city["rest_index_norm"]))
        .median()
    )

    method_view = mo.ui.tabs({
        "Data": overview_view,
        "Correlations": mo.vstack([
            correlation_view,
            mo.md(
                f"Overlapping pairs: cleanliness and overall rating, guests and bedrooms, attractions and restaurants "
                f"(r = {_within_city:.2f} within cities). The final model keeps one of each: overall rating, guests, attractions. "
                f"Without the metro distance, the effect per km from the centre only moves from {final_effects['dist']:+.1f}% to {_dist_without_metro:+.1f}%, so both distances stay in. "
                f"With bedrooms, the effect per guest drops from {final_effects['person_capacity']:+.0f}% to {_guest_with_bedrooms:+.0f}%, so only guests stay in."
            ),
        ]),
        "Models and r²": mo.vstack([
            mo.md(
                f"Model 3 with all predictors explains **{regression_3.loc[0, 'r2']:.1%}** of the price differences, "
                f"the final model without the overlapping predictors **{final_model.loc[0, 'r2']:.1%}**: almost the same, with clearer coefficients."
            ),
            comparison_view,
            regression_view,
            pruned_view,
        ]),
        "Residuals": mo.vstack([
            residual_view,
            mo.md(
                "The charts follow the room filter in the tab “What drives prices”. For all room types the residuals are centred on 0 but not symmetric: "
                "a long tail to the right means some listings are much more expensive than the model predicts. "
                "Against the predicted price there is no strong pattern, only a slight curve at both ends."
            ),
        ]),
    })
    return (method_view,)


@app.cell
def _(method_view, mo, patterns_view, prices_view):
    mo.ui.tabs({
        "What drives prices": prices_view,
        "Gentrification patterns": patterns_view,
        "Method & data": method_view,
    })


if __name__ == "__main__":
    app.run()
