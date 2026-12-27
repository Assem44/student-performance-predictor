import tkinter as tk
from tkinter import messagebox
import pandas as pd
from preprocessing import x_train, y_train, x
from model import build_model

best_model = build_model()
best_model.fit(x_train, y_train)


def predict_performance():
    try:
        hours = float(entry_hours.get())
        prev_score = float(entry_prev.get())
        sleep = float(entry_sleep.get())
        papers = float(entry_papers.get())
        extra = 1 if extra_var.get() == "Yes" else 0

        if not (0 <= prev_score <= 100):
            messagebox.showwarning("Input Warning", "Previous Scores should be between 0 and 100.")
            return


        if not (0 <= hours <= 24 and 0 <= sleep <= 24 and hours + sleep <= 24):
            messagebox.showwarning("Input Warning", "Study + sleep hours must be between 0 and 24.")
            return

        if not (papers >= 0 and papers.is_integer()):
            messagebox.showwarning("Input Warning", "Papers must be a whole number (0 or more).")
            return
        
        new_student = pd.DataFrame([[hours, prev_score, extra, sleep, papers]], columns=x.columns)

        prediction = best_model.predict(new_student)[0]
        prediction = max(0.0, min(100.0, prediction))

        if prediction >= 75:
            color = "#3fb950"
            status = "Excellent"
        elif prediction >= 50:
            color = "#58a6ff"
            status = "Good"
        else:
            color = "#f85149"
            status = "Needs Improvement"

        result_label.config(
            text=f"Predicted Performance Index: {prediction:.2f} / 100\n({status})",
            fg=color
        )

        in_range = (1 <= hours <= 9 and 4 <= sleep <= 9
                    and papers <= 9 and 40 <= prev_score <= 99)
        if in_range:
            note_label.config(text="")
        else:
            note_label.config(text="Note: values are outside the training data,\nso result might be less reliable")

    except ValueError:
        messagebox.showerror("Invalid Input", "Please enter valid numbers in all fields!")

def clear_fields():
    entry_hours.delete(0, tk.END)
    entry_prev.delete(0, tk.END)
    entry_sleep.delete(0, tk.END)
    entry_papers.delete(0, tk.END)
    extra_var.set("No")
    result_label.config(text="Enter student data and click Predict", fg="#8b949e")
    note_label.config(text="")


root = tk.Tk()
root.title("Student Performance Predictor - Linear Regression")
root.configure(bg="#0d1117")
root.resizable(False, False)

header_frame = tk.Frame(root, bg="#161b22", pady=12, padx=20)
header_frame.pack(fill="x", side="top")

tk.Label(
    header_frame,
    text="🎓 Student Performance Predictor",
    font=("Segoe UI", 15, "bold"),
    bg="#161b22",
    fg="#58a6ff"
).pack()

tk.Label(
    header_frame,
    text="Powered by Linear Regression Pipeline",
    font=("Segoe UI", 9),
    bg="#161b22",
    fg="#8b949e"
).pack()

result_frame = tk.Frame(root, bg="#161b22", pady=14, padx=20, highlightbackground="#30363d", highlightthickness=1)
result_frame.pack(fill="x", side="bottom")

result_label = tk.Label(
    result_frame,
    text="Enter student data and click Predict",
    font=("Segoe UI", 11, "bold"),
    bg="#161b22",
    fg="#8b949e",
    height=2
)
result_label.pack()

note_label = tk.Label(result_frame, text="", font=("Segoe UI", 11), bg="#161b22", fg="#d29922")
note_label.pack()

form_frame = tk.Frame(root, bg="#0d1117", padx=30, pady=15)
form_frame.pack(fill="both", expand=True)

label_style = {"font": ("Segoe UI", 10, "bold"), "bg": "#0d1117", "fg": "#e6edf3", "anchor": "w"}
entry_style = {
    "font": ("Segoe UI", 11),
    "bg": "#161b22",
    "fg": "#ffffff",
    "insertbackground": "white",
    "relief": "flat",
    "highlightthickness": 1,
    "highlightbackground": "#30363d",
    "highlightcolor": "#58a6ff",
    "width": 36
}

tk.Label(form_frame, text="1. Hours Studied:", **label_style).pack(fill="x", pady=(0, 2))
entry_hours = tk.Entry(form_frame, **entry_style)
entry_hours.pack(fill="x", ipady=4, pady=(0, 10))

tk.Label(form_frame, text="2. Previous Scores (0 - 100):", **label_style).pack(fill="x", pady=(0, 2))
entry_prev = tk.Entry(form_frame, **entry_style)
entry_prev.pack(fill="x", ipady=4, pady=(0, 10))

tk.Label(form_frame, text="3. Extracurricular Activities:", **label_style).pack(fill="x", pady=(0, 2))
extra_var = tk.StringVar(value="No")
radio_frame = tk.Frame(form_frame, bg="#0d1117")
radio_frame.pack(fill="x", pady=(0, 10))

for option in ["Yes", "No"]:
    tk.Radiobutton(
        radio_frame,
        text=option,
        variable=extra_var,
        value=option,
        font=("Segoe UI", 10),
        bg="#0d1117",
        fg="#e6edf3",
        selectcolor="#161b22",
        activebackground="#0d1117",
        activeforeground="#58a6ff",
        cursor="hand2"
    ).pack(side="left", padx=(0, 20))

tk.Label(form_frame, text="4. Sleep Hours:", **label_style).pack(fill="x", pady=(0, 2))
entry_sleep = tk.Entry(form_frame, **entry_style)
entry_sleep.pack(fill="x", ipady=4, pady=(0, 10))

tk.Label(form_frame, text="5. Sample Question Papers Practiced:", **label_style).pack(fill="x", pady=(0, 2))
entry_papers = tk.Entry(form_frame, **entry_style)
entry_papers.pack(fill="x", ipady=4, pady=(0, 15))

btn_frame = tk.Frame(form_frame, bg="#0d1117")
btn_frame.pack(fill="x")

predict_btn = tk.Button(
    btn_frame,
    text="Predict Score",
    command=predict_performance,
    font=("Segoe UI", 11, "bold"),
    bg="#238636",
    fg="white",
    activebackground="#2ea043",
    activeforeground="white",
    relief="flat",
    cursor="hand2",
    pady=6
)
predict_btn.pack(side="left", fill="x", expand=True, padx=(0, 8))

clear_btn = tk.Button(
    btn_frame,
    text="Clear",
    command=clear_fields,
    font=("Segoe UI", 11),
    bg="#21262d",
    fg="#c9d1d9",
    activebackground="#30363d",
    activeforeground="white",
    relief="flat",
    cursor="hand2",
    pady=6,
    width=10
)
clear_btn.pack(side="right")

root.bind('<Return>', lambda event: predict_performance())

root.mainloop()
