"""
Task 3 - NumPy, Pandas and Matplotlib
Concepts: NumPy, DataFrame, cleaning, groupby, merge, Matplotlib
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")              # save charts to PNG without opening windows
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

# =================================================================
# PART 1 - NumPy
# =================================================================
print("=" * 60)
print("PART 1 - NumPy")
print("=" * 60)

students = ["Asha", "Bala", "Charan", "Deepa"]
subjects = ["Maths", "Science", "English"]

# 4 students x 3 subjects
marks = np.array([
    [78, 85, 92],
    [65, 70, 58],
    [90, 88, 95],
    [55, 62, 70],
])

print("Marks:\n", marks)
print("Shape:", marks.shape)

student_avg = marks.mean(axis=1)            # across subjects (row-wise)
subject_avg = marks.mean(axis=0)            # across students (column-wise)
print("Student averages:", dict(zip(students, student_avg.round(2).tolist())))
print("Subject averages:", dict(zip(subjects, subject_avg.round(2).tolist())))

grace = marks + 5                           # broadcasting a scalar to every cell
grace = np.clip(grace, 0, 100)              # marks cannot go above 100
print("After 5 grace marks:\n", grace)

weights = np.array([0.4, 0.35, 0.25])       # Maths, Science, English (sum = 1)
weighted = np.dot(marks, weights)           # (4x3) . (3,) -> (4,)
print("Weighted scores:", dict(zip(students, weighted.round(2).tolist())))


# =================================================================
# PART 2 - Pandas exploration
# =================================================================
print("\n" + "=" * 60)
print("PART 2 - Pandas exploration")
print("=" * 60)

df = pd.read_csv("employees.csv")

print("\n--- info() ---")
df.info()
print("\n--- describe() ---")
print(df.describe())

print("\n--- loc: rows 0-2, name and salary (by label) ---")
print(df.loc[0:2, ["name", "salary"]])

print("\n--- iloc: first 3 rows, first 2 columns (by position) ---")
print(df.iloc[:3, :2])

print("\n--- Filter: IT employees in Chennai ---")
print(df[(df["department"] == "IT") & (df["city"] == "Chennai")])

print("\n--- Filter: salary between 45000 and 70000 ---")
print(df[df["salary"].between(45000, 70000)][["name", "salary"]])


# =================================================================
# PART 3 - Create departments.csv and a dirty employees file
# =================================================================
departments = pd.DataFrame({
    "department": ["Sales", "HR", "IT", "Finance", "Marketing"],
    "head":       ["Ramesh", "Lakshmi", "Vijay", "Anand", "Kavya"],
    "budget":     [500000, 300000, 900000, 700000, 400000],
})
departments.to_csv("departments.csv", index=False)

# Dirty copy: 2 missing salaries + 1 duplicate row + salary stored as text
dirty = df.copy()
dirty["salary"] = dirty["salary"].astype(str)
dirty.loc[dirty["name"] == "Priya", "salary"] = ""      # missing
dirty.loc[dirty["name"] == "Suresh", "salary"] = ""     # missing
dirty = pd.concat([dirty, dirty[dirty["name"] == "Rahul"]])  # duplicate row
dirty.to_csv("employees_dirty.csv", index=False)


# =================================================================
# PART 4 - Cleaning
# =================================================================
print("\n" + "=" * 60)
print("PART 3 - Cleaning")
print("=" * 60)

emp = pd.read_csv("employees_dirty.csv")
print(f"Before cleaning: {len(emp)} rows | "
      f"missing salaries: {emp['salary'].isna().sum()} | "
      f"duplicates: {emp.duplicated().sum()}")

emp = emp.drop_duplicates()                                  # remove duplicate
emp["salary"] = pd.to_numeric(emp["salary"], errors="coerce")
median_salary = emp["salary"].median()
emp["salary"] = emp["salary"].fillna(median_salary)          # median fill
emp = emp.astype({"id": "int64", "salary": "int64",          # correct types
                  "department": "category", "city": "category"})
emp = emp.reset_index(drop=True)

print(f"Median used for missing salaries: {median_salary:.0f}")
print(f"After cleaning: {len(emp)} rows | "
      f"missing salaries: {emp['salary'].isna().sum()} | "
      f"duplicates: {emp.duplicated().sum()}")
print(emp.dtypes)


# =================================================================
# PART 5 - groupby and merge
# =================================================================
print("\n" + "=" * 60)
print("PART 4 - groupby and merge")
print("=" * 60)

summary = (emp.groupby("department", observed=True)
              .agg(headcount=("id", "count"),
                   avg_salary=("salary", "mean"),
                   max_salary=("salary", "max"))
              .reset_index())
summary["avg_salary"] = summary["avg_salary"].round(0).astype(int)
summary["department"] = summary["department"].astype(str)
print(summary)

order = ["Sales", "HR", "IT", "Finance"]
counts = summary.set_index("department")["headcount"]
print("\nHeadcount: " + " | ".join(f"{d} {counts[d]}" for d in order))

inner = pd.merge(summary, departments, on="department", how="inner")
left = pd.merge(departments, summary, on="department", how="left")
outer = pd.merge(summary, departments, on="department", how="outer")

print("\n--- Inner join (only departments with employees) ---")
print(inner)
print("\n--- Left join (all departments, from departments.csv) ---")
print(left)
print("\n--- Outer join (everything from both sides) ---")
print(outer)

no_employees = outer[outer["headcount"].isna()]["department"].tolist()
print("\nOuter join: department with no employees ->", no_employees)


# =================================================================
# PART 6 - Charts
# =================================================================
print("\n" + "=" * 60)
print("PART 5 - Charts")
print("=" * 60)

insights = {}

# 1. Bar chart - average salary per department
fig, ax = plt.subplots(figsize=(8, 5))
ax.bar(summary["department"], summary["avg_salary"],
       color="#4C72B0", label="Average salary")
ax.axhline(emp["salary"].mean(), color="#C44E52", linestyle="--",
           label=f"Company average ({emp['salary'].mean():,.0f})")
ax.set_title("Average Salary by Department")
ax.set_xlabel("Department")
ax.set_ylabel("Average salary")
ax.legend()
fig.tight_layout()
fig.savefig("bar_avg_salary.png", dpi=120)
plt.close(fig)
top = summary.loc[summary["avg_salary"].idxmax()]
low = summary.loc[summary["avg_salary"].idxmin()]
insights["bar_avg_salary.png"] = (
    f"{top['department']} has the highest average salary ({top['avg_salary']:,}), "
    f"while {low['department']} has the lowest ({low['avg_salary']:,}).")

# 2. Histogram - salary distribution
fig, ax = plt.subplots(figsize=(8, 5))
ax.hist(emp["salary"], bins=5, color="#55A868", edgecolor="white",
        label="Employees")
ax.axvline(median_salary, color="#C44E52", linestyle="--",
           label=f"Median ({median_salary:,.0f})")
ax.set_title("Salary Distribution")
ax.set_xlabel("Salary")
ax.set_ylabel("Number of employees")
ax.yaxis.set_major_locator(MaxNLocator(integer=True))   # whole people only
ax.legend()
fig.tight_layout()
fig.savefig("hist_salary.png", dpi=120)
plt.close(fig)
in_band = emp["salary"].between(45000, 75000).sum()
insights["hist_salary.png"] = (
    f"{in_band} of {len(emp)} employees earn between 45,000 and 75,000, "
    f"so salaries cluster in the middle with few at the extremes.")

# 3. Scatter - department budget vs average salary
fig, ax = plt.subplots(figsize=(8, 5))
for _, row in inner.iterrows():
    ax.scatter(row["budget"], row["avg_salary"], s=row["headcount"] * 120,
               label=f"{row['department']} ({row['headcount']} staff)")
ax.set_title("Department Budget vs Average Salary (bubble size = headcount)")
ax.set_xlabel("Department budget")
ax.set_ylabel("Average salary")
ax.legend()
fig.tight_layout()
fig.savefig("scatter_budget_salary.png", dpi=120)
plt.close(fig)
corr = inner["budget"].corr(inner["avg_salary"])
strength = "strong" if abs(corr) >= 0.7 else "moderate" if abs(corr) >= 0.4 else "weak"
insights["scatter_budget_salary.png"] = (
    f"Budget and average salary show a {strength} positive link "
    f"(correlation {corr:.2f}), but with only 4 departments this is a hint, not a rule.")

# 4. Line chart - student marks across subjects
fig, ax = plt.subplots(figsize=(8, 5))
for name, row in zip(students, marks):
    ax.plot(subjects, row, marker="o", label=name)
ax.plot(subjects, subject_avg, color="black", linestyle="--",
        marker="s", label="Class average")
ax.set_title("Student Marks by Subject")
ax.set_xlabel("Subject")
ax.set_ylabel("Marks")
ax.set_ylim(0, 100)
ax.legend()
fig.tight_layout()
fig.savefig("line_student_marks.png", dpi=120)
plt.close(fig)
best_idx = int(np.argmax(student_avg))
best = students[best_idx]
above = int((marks[best_idx] > subject_avg).sum())
insights["line_student_marks.png"] = (
    f"{best} has the best average and beats the class average in "
    f"{above} of {len(subjects)} subjects, and "
    f"{subjects[int(np.argmax(subject_avg))]} has the highest class average "
    f"({subject_avg.max():.2f}).")

for file, text in insights.items():
    print(f"{file}: {text}")
