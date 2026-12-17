import tkinter as tk
from tkinter import ttk, messagebox
import pandas as pd
import joblib


# ============================================================
# LOAD TRAINED MODEL
# ============================================================

model = joblib.load("diabetes_gradient_boosting_model.pkl")


# ============================================================
# DATASET RANGES
# ============================================================

RANGES = {
    "Age": (19, 90),
    "Alcohol / Week": (0, 10),
    "Physical Activity / Week": (0, 833),
    "Diet Score": (0, 10),
    "Sleep Hours / Day": (3, 10),
    "Screen Time / Day": (0.5, 16.8),
    "BMI": (15, 39.2),
    "Waist-to-Hip Ratio": (0.67, 1.06),
    "Systolic BP": (90, 179),
    "Diastolic BP": (50, 110),
    "Heart Rate": (40, 105),
    "Total Cholesterol": (100, 318),
    "HDL Cholesterol": (20, 98),
    "LDL Cholesterol": (50, 263),
    "Triglycerides": (30, 344),
    "Fasting Glucose": (60, 172),
    "Postprandial Glucose": (70, 287),
    "Insulin Level": (2, 32.2),
    "HbA1c": (4, 9.8)
}


# ============================================================
# WINDOW
# ============================================================

root = tk.Tk()
root.title("Diabetes Prediction System")
root.geometry("1000x750")
root.minsize(800, 600)


# ============================================================
# TITLE
# ============================================================

title = tk.Label(
    root,
    text="DIABETES PREDICTION SYSTEM",
    font=("Arial", 22, "bold")
)

title.pack(pady=(15, 3))


subtitle = tk.Label(
    root,
    text="Gradient Boosting Classifier",
    font=("Arial", 11)
)

subtitle.pack(pady=(0, 10))


# ============================================================
# SCROLLABLE AREA
# ============================================================

container = tk.Frame(root)

container.pack(
    fill="both",
    expand=True,
    padx=15,
    pady=5
)


canvas = tk.Canvas(
    container,
    highlightthickness=0
)

scrollbar = ttk.Scrollbar(
    container,
    orient="vertical",
    command=canvas.yview
)

canvas.configure(
    yscrollcommand=scrollbar.set
)


scrollbar.pack(
    side="right",
    fill="y"
)

canvas.pack(
    side="left",
    fill="both",
    expand=True
)


# Frame placed inside canvas

main_frame = tk.Frame(canvas)

canvas_window = canvas.create_window(
    (0, 0),
    window=main_frame,
    anchor="nw"
)


# ============================================================
# UPDATE SCROLL REGION
# ============================================================

def update_scroll_region(event=None):

    canvas.configure(
        scrollregion=canvas.bbox("all")
    )


main_frame.bind(
    "<Configure>",
    update_scroll_region
)


# Make inner frame same width as canvas

def resize_inner_frame(event):

    canvas.itemconfig(
        canvas_window,
        width=event.width
    )


canvas.bind(
    "<Configure>",
    resize_inner_frame
)


# ============================================================
# MOUSE WHEEL SCROLLING
# ============================================================

def mouse_wheel(event):

    canvas.yview_scroll(
        int(-1 * (event.delta / 120)),
        "units"
    )


canvas.bind_all(
    "<MouseWheel>",
    mouse_wheel
)


# ============================================================
# INPUT STORAGE
# ============================================================

entries = {}


# ============================================================
# ADD NUMERICAL ENTRY
# ============================================================

def add_entry(parent, label, row, column):

    tk.Label(
        parent,
        text=label,
        font=("Arial", 10)
    ).grid(
        row=row,
        column=column,
        padx=(10, 5),
        pady=7,
        sticky="w"
    )

    entry = tk.Entry(
        parent,
        width=14,
        font=("Arial", 10)
    )

    entry.grid(
        row=row,
        column=column + 1,
        padx=5,
        pady=7
    )

    minimum, maximum = RANGES[label]

    range_label = tk.Label(
        parent,
        text=f"{minimum} - {maximum}",
        font=("Arial", 8)
    )

    range_label.grid(
        row=row,
        column=column + 2,
        padx=(2, 10),
        pady=7,
        sticky="w"
    )

    entries[label] = entry


# ============================================================
# ADD DROPDOWN
# ============================================================

def add_combobox(parent, label, values, row, column):

    tk.Label(
        parent,
        text=label,
        font=("Arial", 10)
    ).grid(
        row=row,
        column=column,
        padx=10,
        pady=7,
        sticky="w"
    )

    combo = ttk.Combobox(
        parent,
        values=values,
        width=13,
        state="readonly",
        font=("Arial", 10)
    )

    combo.grid(
        row=row,
        column=column + 1,
        padx=10,
        pady=7
    )

    combo.current(0)

    entries[label] = combo


# ============================================================
# PATIENT INFORMATION
# ============================================================

patient_frame = tk.LabelFrame(
    main_frame,
    text="Patient Information",
    font=("Arial", 11, "bold"),
    padx=15,
    pady=10
)

patient_frame.pack(
    fill="x",
    padx=10,
    pady=8
)


add_entry(
    patient_frame,
    "Age",
    0,
    0
)

add_combobox(
    patient_frame,
    "Gender",
    ["female", "male", "other"],
    0,
    3
)

add_combobox(
    patient_frame,
    "Smoking Status",
    ["never", "former", "current"],
    1,
    0
)


# ============================================================
# LIFESTYLE
# ============================================================

lifestyle_frame = tk.LabelFrame(
    main_frame,
    text="Lifestyle",
    font=("Arial", 11, "bold"),
    padx=15,
    pady=10
)

lifestyle_frame.pack(
    fill="x",
    padx=10,
    pady=8
)


add_entry(
    lifestyle_frame,
    "Alcohol / Week",
    0,
    0
)

add_entry(
    lifestyle_frame,
    "Physical Activity / Week",
    0,
    3
)

add_entry(
    lifestyle_frame,
    "Diet Score",
    1,
    0
)

add_entry(
    lifestyle_frame,
    "Sleep Hours / Day",
    1,
    3
)

add_entry(
    lifestyle_frame,
    "Screen Time / Day",
    2,
    0
)


# ============================================================
# MEDICAL HISTORY
# ============================================================

medical_frame = tk.LabelFrame(
    main_frame,
    text="Medical History",
    font=("Arial", 11, "bold"),
    padx=15,
    pady=10
)

medical_frame.pack(
    fill="x",
    padx=10,
    pady=8
)


add_combobox(
    medical_frame,
    "Family History of Diabetes",
    ["No", "Yes"],
    0,
    0
)

add_combobox(
    medical_frame,
    "Hypertension History",
    ["No", "Yes"],
    0,
    3
)

add_combobox(
    medical_frame,
    "Cardiovascular History",
    ["No", "Yes"],
    1,
    0
)


# ============================================================
# BODY MEASUREMENTS
# ============================================================

body_frame = tk.LabelFrame(
    main_frame,
    text="Body Measurements",
    font=("Arial", 11, "bold"),
    padx=15,
    pady=10
)

body_frame.pack(
    fill="x",
    padx=10,
    pady=8
)


add_entry(
    body_frame,
    "BMI",
    0,
    0
)

add_entry(
    body_frame,
    "Waist-to-Hip Ratio",
    0,
    3
)

add_entry(
    body_frame,
    "Systolic BP",
    1,
    0
)

add_entry(
    body_frame,
    "Diastolic BP",
    1,
    3
)

add_entry(
    body_frame,
    "Heart Rate",
    2,
    0
)


# ============================================================
# LABORATORY VALUES
# ============================================================

lab_frame = tk.LabelFrame(
    main_frame,
    text="Laboratory Values",
    font=("Arial", 11, "bold"),
    padx=15,
    pady=10
)

lab_frame.pack(
    fill="x",
    padx=10,
    pady=8
)


add_entry(
    lab_frame,
    "Total Cholesterol",
    0,
    0
)

add_entry(
    lab_frame,
    "HDL Cholesterol",
    0,
    3
)

add_entry(
    lab_frame,
    "LDL Cholesterol",
    1,
    0
)

add_entry(
    lab_frame,
    "Triglycerides",
    1,
    3
)

add_entry(
    lab_frame,
    "Fasting Glucose",
    2,
    0
)

add_entry(
    lab_frame,
    "Postprandial Glucose",
    2,
    3
)

add_entry(
    lab_frame,
    "Insulin Level",
    3,
    0
)

add_entry(
    lab_frame,
    "HbA1c",
    3,
    3
)


# ============================================================
# VALIDATE INPUTS
# ============================================================

def validate_inputs():

    for field, (minimum, maximum) in RANGES.items():

        value_text = entries[field].get().strip()

        if value_text == "":

            messagebox.showerror(
                "Missing Input",
                f"Please enter a value for:\n\n{field}"
            )

            entries[field].focus()

            return False

        try:

            value = float(value_text)

        except ValueError:

            messagebox.showerror(
                "Invalid Input",
                f"{field} must contain a number."
            )

            entries[field].focus()

            return False

        if value < minimum or value > maximum:

            messagebox.showerror(
                "Value Out of Range",
                f"{field} is outside the allowed dataset range.\n\n"
                f"Allowed range: {minimum} - {maximum}\n"
                f"Entered value: {value}"
            )

            entries[field].focus()

            return False

    return True


# ============================================================
# PREDICTION
# ============================================================

def predict_diabetes():

    if not validate_inputs():
        return

    try:

        family_history = (
            1
            if entries["Family History of Diabetes"].get() == "Yes"
            else 0
        )

        hypertension = (
            1
            if entries["Hypertension History"].get() == "Yes"
            else 0
        )

        cardiovascular = (
            1
            if entries["Cardiovascular History"].get() == "Yes"
            else 0
        )


        patient_data = {

            "Age":
                float(entries["Age"].get()),

            "gender":
                entries["Gender"].get(),

            "smoking_status":
                entries["Smoking Status"].get(),

            "alcohol_consumption_per_week":
                float(entries["Alcohol / Week"].get()),

            "physical_activity_minutes_per_week":
                float(entries["Physical Activity / Week"].get()),

            "diet_score":
                float(entries["Diet Score"].get()),

            "sleep_hours_per_day":
                float(entries["Sleep Hours / Day"].get()),

            "screen_time_hours_per_day":
                float(entries["Screen Time / Day"].get()),

            "family_history_diabetes":
                family_history,

            "hypertension_history":
                hypertension,

            "cardiovascular_history":
                cardiovascular,

            "bmi":
                float(entries["BMI"].get()),

            "waist_to_hip_ratio":
                float(entries["Waist-to-Hip Ratio"].get()),

            "systolic_bp":
                float(entries["Systolic BP"].get()),

            "diastolic_bp":
                float(entries["Diastolic BP"].get()),

            "heart_rate":
                float(entries["Heart Rate"].get()),

            "cholesterol_total":
                float(entries["Total Cholesterol"].get()),

            "hdl_cholesterol":
                float(entries["HDL Cholesterol"].get()),

            "ldl_cholesterol":
                float(entries["LDL Cholesterol"].get()),

            "triglycerides":
                float(entries["Triglycerides"].get()),

            "glucose_fasting":
                float(entries["Fasting Glucose"].get()),

            "glucose_postprandial":
                float(entries["Postprandial Glucose"].get()),

            "insulin_level":
                float(entries["Insulin Level"].get()),

            "hba1c":
                float(entries["HbA1c"].get())
        }


        patient_df = pd.DataFrame(
            [patient_data]
        )


        prediction = model.predict(
            patient_df
        )[0]

        probability = model.predict_proba(
            patient_df
        )[0][1]


        if prediction == 1:

            result_text = "DIABETES"

        else:

            result_text = "NO DIABETES"


        result_label.config(
            text=result_text
        )

        probability_label.config(
            text=f"Probability of diabetes: "
                 f"{probability * 100:.2f}%"
        )


        # Scroll to result

        canvas.update_idletasks()

        canvas.yview_moveto(1.0)


    except Exception as error:

        messagebox.showerror(
            "Prediction Error",
            f"Something went wrong:\n\n{error}"
        )


# ============================================================
# BUTTON
# ============================================================

predict_button = tk.Button(
    main_frame,
    text="PREDICT DIABETES",
    font=("Arial", 13, "bold"),
    padx=25,
    pady=10,
    command=predict_diabetes
)

predict_button.pack(
    pady=15
)


# ============================================================
# RESULT
# ============================================================

result_frame = tk.LabelFrame(
    main_frame,
    text="Prediction Result",
    font=("Arial", 11, "bold"),
    padx=15,
    pady=15
)

result_frame.pack(
    fill="x",
    padx=10,
    pady=10
)


result_label = tk.Label(
    result_frame,
    text="Enter patient information",
    font=("Arial", 18, "bold")
)

result_label.pack(
    pady=5
)


probability_label = tk.Label(
    result_frame,
    text="",
    font=("Arial", 11)
)

probability_label.pack(
    pady=5
)


# ============================================================
# START APPLICATION
# ============================================================

root.mainloop()
