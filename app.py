
from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

# Load the trained model
model = joblib.load("hospital_cost_model.pkl")

# Exact features used during model training
FEATURES = [
    "Age",
    "Year_of_Admission",
    "Length_of_Stay",
    "Satisfaction",
    "Gender",
    "Condition",
    "Medication",
    "Patient_State",
    "Readmission",
    "Outcome",
    "Insurance_Claimed"
]


@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None
    error = None

    if request.method == "POST":

        try:
            # Numerical inputs
            patient_data = {
                "Age": float(request.form["Age"]),
                "Year_of_Admission": int(request.form["Year_of_Admission"]),
                "Length_of_Stay": float(request.form["Length_of_Stay"]),
                "Satisfaction": float(request.form["Satisfaction"]),

                # Categorical inputs
                "Gender": request.form["Gender"],
                "Condition": request.form["Condition"],
                "Medication": request.form["Medication"],
                "Patient_State": request.form["Patient_State"],
                "Readmission": request.form["Readmission"],
                "Outcome": request.form["Outcome"],
                "Insurance_Claimed": request.form["Insurance_Claimed"]
            }

            # Create DataFrame in exact training order
            new_patient = pd.DataFrame(
                [patient_data],
                columns=FEATURES
            )

            # Predict hospital cost
            result = model.predict(new_patient)[0]

            prediction = round(float(result), 2)

        except (ValueError, KeyError) as e:
            error = "Please enter valid values in all fields."

        except Exception as e:
            error = f"Prediction error: {str(e)}"

    return render_template(
        "index.html",
        prediction=prediction,
        error=error
    )


if __name__ == "__main__":
    app.run(debug=True)
