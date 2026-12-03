import pickle
import numpy as np
from pathlib import Path
from flask import Flask, render_template, request

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent

# Load existing models
with open(BASE_DIR / "regressor.pkl", "rb") as f:
    dtr = pickle.load(f)

with open(BASE_DIR / "classifier.pkl", "rb") as f:
    dtc = pickle.load(f)

with open(BASE_DIR / "ohe (1).pkl", "rb") as f:
    ohe = pickle.load(f)


@app.route("/", methods=["GET", "POST"])
def home():

    if request.method == "POST":
        try:
            # Categorical features
            new_cat = [[
                request.form["station_id"],
                request.form["monitoring_zone"],
                request.form["zone_category"],
                request.form["district"],
                request.form["season_window"]
            ]]

            # Numerical features
            new_num = [[
                float(request.form["month"]),
                float(request.form["upper_catchment_rainfall_24h_mm"]),
                float(request.form["cumulative_72h_rainfall_mm"]),
                float(request.form["ambient_temp_c"]),
                float(request.form["snowmelt_rate_index"]),
                float(request.form["soil_saturation_pct"]),
                float(request.form["current_gauge_sangam_ft"]),
                float(request.form["current_gauge_ram_munshi_bagh_ft"]),
                float(request.form["current_discharge_cusecs"]),
                float(request.form["spill_channel_utilization_pct"]),
                float(request.form["dewatering_pumps_active_pct"]),
                float(request.form["drainage_clogging_index"])
            ]]

            # Encode categorical features
            encoded = ohe.transform(new_cat)

            # Combine features in the same order as your previous app
            final_input = np.hstack((new_num, encoded))

            # Check feature count
            if hasattr(dtr, "n_features_in_"):
                if final_input.shape[1] != dtr.n_features_in_:
                    raise ValueError(
                        f"Regressor expects {dtr.n_features_in_} features, "
                        f"but received {final_input.shape[1]}."
                    )

            if hasattr(dtc, "n_features_in_"):
                if final_input.shape[1] != dtc.n_features_in_:
                    raise ValueError(
                        f"Classifier expects {dtc.n_features_in_} features, "
                        f"but received {final_input.shape[1]}."
                    )

            # Make predictions
            reg_result = np.asarray(
                dtr.predict(final_input)
            ).reshape(-1)

            class_result = np.asarray(
                dtc.predict(final_input)
            ).reshape(-1)

            if len(reg_result) != 2:
                raise ValueError(
                    "Expected 2 regression predictions, received "
                    + str(len(reg_result))
                )

            if len(class_result) != 3:
                raise ValueError(
                    "Expected 3 classification predictions, received "
                    + str(len(class_result))
                )

            results = {
                "gauge": round(float(reg_result[0]), 2),
                "waterlogging": round(float(reg_result[1]), 2),
                "classifications": [
                    ("Flood Alert Level", class_result[0]),
                    ("Flood Emergency", class_result[1]),
                    ("Recommended IFC Protocol", class_result[2])
                ]
            }

            return render_template(
                "index.html",
                results=results,
                selected_station=request.form["station_id"],
                form_data=request.form
            )

        except Exception as e:
            return render_template(
                "index.html",
                error=str(e),
                form_data=request.form
            )

    return render_template("index.html")


if __name__ == "__main__":
    app.run(debug=True)