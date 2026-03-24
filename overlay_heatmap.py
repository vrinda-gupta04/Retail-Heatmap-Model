import matplotlib.pyplot as plt
from PIL import Image
import pandas as pd
import numpy as np
from scipy.ndimage import gaussian_filter
from matplotlib.path import Path
import os
from matplotlib.colors import LinearSegmentedColormap

# =========================
# SAFE UTILITIES (NEW — NON-INTRUSIVE)
# =========================
def safe_normalize(arr):
    if np.all(np.isnan(arr)):
        return arr
    m = np.nanmax(arr)
    return arr / m if (m is not None and m > 0) else arr

def safe_mean(x):
    valid = x[~np.isnan(x)]
    if valid.size == 0:
        return 0.0
    return float(valid.mean())

def find_col(cols, keyword):
    matches = [c for c in cols if keyword in c]
    if not matches:
        raise ValueError(f"Required column containing '{keyword}' not found in sales file.")
    return matches[0]

# =========================
# ENTROPY WEIGHT FUNCTION (NEW)
# =========================
def entropy_weights(df, cols):

    data = df[cols].values.astype(float)

    # Step 1: Normalize column-wise
    col_sums = data.sum(axis=0) + 1e-9
    P = data / col_sums

    # Step 2: Entropy
    n = max(len(df), 2)
    k = 1 / np.log(n + 1e-9)

    entropy = -k * np.sum(P * np.log(P + 1e-9), axis=0)

    # Step 3: Diversification
    d = 1 - entropy

    # Step 4: Weights
    weights = d / (d.sum() + 1e-9)

    return dict(zip(cols, weights))

def hybrid_weights(entropy_w, priority_w, alpha=0.6):
    final = {}

    for k in entropy_w:
        final[k] = (
            alpha * entropy_w[k] +
            (1 - alpha) * priority_w[k]
        )

    total = sum(final.values())
    final = {k: v / total for k, v in final.items()}

    return final

# =========================
# FILES
# =========================
layout_file = "HC Phoenix_market city Final (1)_Page_5.png"
sales_file = "Planowise Sales Data.xlsx"

img = Image.open("HC Phoenix_market city Final (1)_Page_5.png")
w, h = img.size

# =========================
# USER INPUTS
# =========================
store = input("Enter store name EXACTLY as in file: ").strip()
level = input("Heatmap level (department/subclass): ").lower().strip()
if level not in {"department", "subclass"}:
    raise ValueError("Invalid heatmap level. Use 'department' or 'subclass'.")

# =========================
# AUTO FOLDER (UNCHANGED)
# =========================
save_dir = f"{store}_{level}_heatmaps"
os.makedirs(save_dir, exist_ok=True)

def save(name):
    return os.path.join(save_dir, name)

print(f"\n✅ Files will save in: {save_dir}/")

# =========================
# CONSUMER SURVEY INTEGRATION (COUNT BASED)
# =========================
print("\nLoading consumer interaction survey...")

try:

    survey = pd.read_excel("Consumer Interaction.xlsx")

    # clean text
    survey = survey.map(
        lambda x: str(x).lower().strip() if pd.notnull(x) else x
    )

    # zone keyword mapping
    zone_map = {
        "entrance": "entrance",
        "promo": "promo",
        "promotional": "promo",
        "display": "promo",
        "aisle": "aisles",
        "aisles": "aisles",
        "billing": "billing",
        "counter": "billing",
        "checkout": "billing",
        "back": "back",
        "corner": "back"
    }

    # zone counters
    dynamic_counts = {
        "entrance": 0,
        "promo": 0,
        "aisles": 0,
        "billing": 0,
        "back": 0
    }

    # columns containing zone answers
    zone_columns = [1, 3, 4, 6]

    for col in zone_columns:

        if col >= survey.shape[1]:
            continue

        for val in survey.iloc[:, col].dropna():

            # split comma separated answers
            answers = str(val).split(",")

            for ans in answers:

                ans = ans.strip().lower()

                for key in zone_map:

                    if key in ans:

                        zone = zone_map[key]

                        dynamic_counts[zone] += 1
                        break

    print("\nSurvey mention counts:")
    print(dynamic_counts)

    # normalize counts
    max_val = max(dynamic_counts.values())

    if max_val == 0:
        max_val = 1

    survey_weights = {
        k: v / max_val
        for k, v in dynamic_counts.items()
    }

    print("\nSurvey normalized weights:")
    print(survey_weights)

except Exception as e:

    print("⚠️ Survey file not usable, using default weights")
    print(e)

    survey_weights = None

# =========================
# SHOWROOM BOUNDARY
# =========================
print("\nMark showroom boundary")

boundary = []
fig, ax = plt.subplots(figsize=(8, 14))
ax.imshow(img)

def bclick(e):
    if e.xdata is None:
        return
    x, y = int(e.xdata), int(e.ydata)
    boundary.append((x, y))
    ax.plot(x, y, 'go')
    if len(boundary) > 1:
        xs, ys = zip(*boundary[-2:])
        ax.plot(xs, ys, 'g-')
    plt.draw()

fig.canvas.mpl_connect("button_press_event", bclick)
plt.show()

if len(boundary) < 3:
    raise ValueError("Showroom boundary needs at least 3 points.")

poly = Path(boundary, closed=True)
yy, xx = np.mgrid[:h, :w]
# Use pixel centers and a small positive radius to avoid inward erosion
# at the boundary when creating the showroom mask.
coords = np.vstack(((xx + 0.5).flatten(), (yy + 0.5).flatten())).T
mask = poly.contains_points(coords, radius=0.5).reshape(h, w)
if not np.any(mask):
    raise ValueError("Showroom boundary mask is empty. Please re-mark the boundary.")

# =========================
# CONSUMER ZONES
# =========================
default_weights = {
    "entrance": 0.9,
    "promo": 1.0,
    "aisles": 0.7,
    "billing": 0.8,
    "back": 0.5
}

weights = survey_weights if survey_weights else default_weights
zone_list = list(weights.keys())

print("\nMark CONSUMER ZONES")

zones = []
clicks = []
current = zone_list[0]

fig, ax = plt.subplots(figsize=(8, 14))
ax.imshow(img)

label = ax.text(
    20, 40, f"Zone: {current}",
    color="red", fontsize=14,
    bbox=dict(facecolor="white")
)

def key(e):
    global current
    if e.key and e.key.isdigit():
        i = int(e.key) - 1
        if i < len(zone_list):
            current = zone_list[i]
            label.set_text(f"Zone: {current}")
            plt.draw()

def click(e):
    if e.xdata is None:
        return
    x, y = int(e.xdata), int(e.ydata)
    clicks.append((x, y))
    if len(clicks) % 2 == 0:
        (x1, y1), (x2, y2) = clicks[-2], clicks[-1]
        zones.append({
            "Zone": current,
            "x1": min(x1, x2),
            "y1": min(y1, y2),
            "x2": max(x1, x2),
            "y2": max(y1, y2)
        })
        ax.add_patch(
            plt.Rectangle(
                (min(x1, x2), min(y1, y2)),
                abs(x2 - x1),
                abs(y2 - y1),
                fill=False,
                color="red"
            )
        )
        plt.draw()

fig.canvas.mpl_connect("key_press_event", key)
fig.canvas.mpl_connect("button_press_event", click)
plt.show()
if not zones:
    raise ValueError("No consumer zones were marked.")

# =========================
# CONSUMER HEATMAP
# =========================
consumer = np.zeros((h, w))

sigma = 14 if level == "department" else 7

for z in zones:

    val = weights[z["Zone"]]

    m = np.zeros((h, w))

    # Fill the entire zone area
    m[z["y1"]:z["y2"], z["x1"]:z["x2"]] = val

    consumer += gaussian_filter(m, sigma)

# Prevent heatmap shrinkage (edge-correct blur)

consumer_filled = np.nan_to_num(consumer, nan=0.0)
mask_float = mask.astype(float)

blurred_values = gaussian_filter(consumer_filled, 8)
blurred_mask = gaussian_filter(mask_float, 8)

with np.errstate(invalid="ignore", divide="ignore"):
    consumer = blurred_values / blurred_mask

consumer[~mask] = np.nan
consumer = safe_normalize(consumer)
consumer = np.clip(consumer, 0, 1)

plt.imshow(img)
im = plt.imshow(consumer, cmap="RdYlBu_r", alpha=0.5)
plt.colorbar(im, label="Interaction Level (Low → High)")
plt.axis("off")
plt.savefig(save("03_consumer_overlay.png"), dpi=300, bbox_inches="tight")
plt.close()

# =========================
# SALES DATA PREP (UNCHANGED)
# =========================
sales = pd.read_excel(sales_file)
sales.columns = sales.columns.str.strip().str.lower()

store_col = find_col(sales.columns, "location")
dept_col = find_col(sales.columns, "department")
subclass_col = find_col(sales.columns, "subclass")
qty_col = find_col(sales.columns, "qty")
val_col = find_col(sales.columns, "val")

# =========================
# MAP ZONES TO DEPARTMENT
# =========================
dept_map = dict(zip(
    sales[subclass_col].astype(str).str.lower().str.strip(),
    sales[dept_col].astype(str).str.lower().str.strip()
))

sales = sales[sales[store_col].fillna("").astype(str).str.lower().str.strip() == store.lower().strip()]

if len(sales) == 0:
    raise ValueError("Store mismatch")

group_col = subclass_col if level == "subclass" else dept_col
level_name = "Subclass" if level == "subclass" else "Department"

sales[group_col] = sales[group_col].astype(str).str.strip().str.lower()

grouped = sales.groupby(group_col).agg({
    qty_col: "sum",
    val_col: "sum"
}).reset_index()

qty_dict = dict(zip(grouped[group_col], grouped[qty_col]))
val_dict = dict(zip(grouped[group_col], grouped[val_col]))
if not qty_dict or not val_dict:
    raise ValueError("No grouped sales records found for selected store and level.")

max_qty = max(qty_dict.values())
max_val = max(val_dict.values())
if max_qty <= 0 or max_val <= 0:
    raise ValueError("Sales totals are zero/invalid; cannot normalize heatmaps.")

for k in qty_dict:
    qty_dict[k] /= max_qty
for k in val_dict:
    val_dict[k] /= max_val

sales_keys = list(qty_dict.keys())
if not sales_keys:
    raise ValueError("No sales keys available to mark zones.")

# =========================
# MARK SALES ZONES
# =========================
print(f"\nMark SALES zones ({level_name})")

zones2 = []
clicks = []
current_idx = 0
current = sales_keys[current_idx]

fig, ax = plt.subplots(figsize=(8, 14))
ax.imshow(img)

label = ax.text(
    20, 40, f"{level_name}: {current}",
    color="yellow", fontsize=14,
    bbox=dict(facecolor="black")
)

def key2(e):
    global current_idx, current
    if e.key == "n":
        current_idx = (current_idx + 1) % len(sales_keys)
    elif e.key == "p":
        current_idx = (current_idx - 1) % len(sales_keys)
    elif e.key and e.key.isdigit():
        i = int(e.key) - 1
        if i < len(sales_keys):
            current_idx = i

    current = sales_keys[current_idx]
    label.set_text(f"{level_name}: {current}")
    plt.draw()

def click2(e):
    if e.xdata is None:
        return
    x, y = int(e.xdata), int(e.ydata)
    clicks.append((x, y))
    if len(clicks) % 2 == 0:
        (x1, y1), (x2, y2) = clicks[-2], clicks[-1]
        zones2.append({
            "key": current,
            "x1": min(x1, x2),
            "y1": min(y1, y2),
            "x2": max(x1, x2),
            "y2": max(y1, y2)
        })
        ax.add_patch(
            plt.Rectangle(
                (min(x1, x2), min(y1, y2)),
                abs(x2 - x1),
                abs(y2 - y1),
                fill=False,
                color="yellow"
            )
        )
        plt.draw()

fig.canvas.mpl_connect("key_press_event", key2)
fig.canvas.mpl_connect("button_press_event", click2)
plt.show()
if not zones2:
    raise ValueError("No sales zones were marked.")

# =========================
# QUANTITY HEATMAP (RESTORED)
# =========================
qty_hm = np.zeros((h, w))

# define sigma ONCE before loop
sigma = 18 if level == "department" else 8

for z in zones2:
    val = qty_dict[z["key"]]
    m = np.zeros((h, w))
    area = (z["x2"] - z["x1"]) * (z["y2"] - z["y1"])
    adjusted_val = val / np.sqrt(area)
    m[z["y1"]:z["y2"], z["x1"]:z["x2"]] = adjusted_val
    qty_hm += gaussian_filter(m, sigma)

qty_hm[~mask] = np.nan
qty_hm = safe_normalize(qty_hm)
qty_hm = np.clip(qty_hm, 0, 1)

plt.imshow(img)
im = plt.imshow(qty_hm, cmap="RdYlBu_r", alpha=0.65)
plt.colorbar(im, label="Quantity Sales Level (Low → High)")
plt.axis("off")
plt.savefig(save("06_quantity_overlay.png"), dpi=300, bbox_inches="tight")
plt.close()

# =========================
# VALUE HEATMAP (RESTORED)
# =========================
val_hm = np.zeros((h, w))

sigma = 18 if level == "department" else 8

for z in zones2:
    val = val_dict[z["key"]]
    m = np.zeros((h, w))
    m[z["y1"]:z["y2"], z["x1"]:z["x2"]] = val
    val_hm += gaussian_filter(m, sigma)

val_hm[~mask] = np.nan
val_hm = safe_normalize(val_hm)
val_hm = np.clip(val_hm, 0, 1)

plt.imshow(img)
im = plt.imshow(val_hm, cmap="RdYlBu_r", alpha=0.65)
plt.colorbar(im, label="Value Sales Level (Low → High)")
plt.axis("off")
plt.savefig(save("07_value_overlay.png"), dpi=300, bbox_inches="tight")
plt.close()

# =========================
# COMBINED HEATMAP (FIXED — NO SHRINK)
# =========================
print("\nGenerating COMBINED performance heatmap...")

# =========================
# ENTROPY FOR HEATMAP (NEW)
# =========================

print("\nCalculating entropy weights for heatmap...")

# Flatten valid pixels only (inside store mask)
valid_pixels = mask & ~np.isnan(consumer) & ~np.isnan(qty_hm) & ~np.isnan(val_hm)

consumer_flat = consumer[valid_pixels]
qty_flat = qty_hm[valid_pixels]
value_flat = val_hm[valid_pixels]

heatmap_df = pd.DataFrame({
    "consumer": consumer_flat,
    "qty": qty_flat,
    "value": value_flat
})

priority_weights_hm = {
    "consumer": 0.5,
    "qty": 0.25,
    "value": 0.25
}

priority_weights_tbl = {
    "consumer_score": 0.5,
    "qty_score": 0.25,
    "value_score": 0.25
}

if len(heatmap_df) == 0:
    print("⚠️ No valid pixels found for entropy. Using equal weights.")
    w_c_hm, w_q_hm, w_v_hm = 1/3, 1/3, 1/3

else:
    heatmap_weights = entropy_weights(
        heatmap_df,
        ["consumer", "qty", "value"]
    )

    hybrid_hm = hybrid_weights(
        heatmap_weights,
        priority_weights_hm,
        alpha=0.6
    )

    w_c_hm = hybrid_hm["consumer"]
    w_q_hm = hybrid_hm["qty"]
    w_v_hm = hybrid_hm["value"]

# Ensure consumer never gets ignored
w_c_hm = max(w_c_hm, 0.3)

# Re-normalize after adjustment
total = w_c_hm + w_q_hm + w_v_hm
w_c_hm /= total
w_q_hm /= total
w_v_hm /= total

print("\n📊 Heatmap Entropy Weights:")
print(f"Consumer Weight : {w_c_hm:.4f}")
print(f"Quantity Weight : {w_q_hm:.4f}")
print(f"Value Weight    : {w_v_hm:.4f}")

# =========================
# COMBINED HEATMAP (ENTROPY-BASED)
# =========================

combined_raw = (
    w_c_hm * consumer +
    w_q_hm * qty_hm +
    w_v_hm * val_hm
)

# prevent edge bleeding during blur
combined_filled = np.nan_to_num(combined_raw, nan=0.0)
mask_float = mask.astype(float)

blurred_values = gaussian_filter(combined_filled, 15)
blurred_mask = gaussian_filter(mask_float, 15)

# avoid divide by zero
with np.errstate(invalid="ignore", divide="ignore"):
    combined = blurred_values / blurred_mask

combined[~mask] = np.nan
combined = safe_normalize(combined)
combined = np.clip(combined, 0, 1)

cmap_combined = LinearSegmentedColormap.from_list(
    "retail_perf",
    ["#1f4e79", "#2ca7a0", "#ffe066", "#d62828"]
)

plt.imshow(img)
im = plt.imshow(combined, cmap=cmap_combined, alpha=0.65)
plt.colorbar(im, label="Retail Performance Index (Low → High)")
plt.axis("off")
plt.savefig(save("09_combined_overlay.png"), dpi=300, bbox_inches="tight")
plt.close()

# =========================
# EXPORT MATRICES (UNCHANGED)
# =========================
np.save(save("consumer_matrix.npy"), consumer)
np.save(save("qty_matrix.npy"), qty_hm)
np.save(save("value_matrix.npy"), val_hm)
np.save(save("combined_matrix.npy"), combined)

# =========================
# ORIGINAL PER-STORE CSV (PRESERVED)
# =========================
summary_rows = []

for z in zones2:

    x1, x2 = z["x1"], z["x2"]
    y1, y2 = z["y1"], z["y2"]

    cons_slice = consumer[y1:y2, x1:x2]
    qty_slice = qty_hm[y1:y2, x1:x2]
    val_slice = val_hm[y1:y2, x1:x2]

    consumer_score = safe_mean(cons_slice)
    qty_score = safe_mean(qty_slice)
    value_score = safe_mean(val_slice)

    combined_score = 0  # placeholder (will compute later using entropy)

    if level == "department":
        department_value = z["key"]
    else:
        department_value = dept_map.get(z["key"], "unknown")
    
    summary_rows.append({
    "store": store,
    "level": level_name,
    "department": department_value,
    "subclass": z["key"],
    "consumer_score": consumer_score,
    "qty_score": qty_score,
    "value_score": value_score,
    "combined_score": combined_score
})

summary_df = pd.DataFrame(summary_rows)
summary_df = summary_df.dropna()

# =========================
# APPLY ENTROPY WEIGHTS (NEW)
# =========================

weight_dict = entropy_weights(
    summary_df,
    ["consumer_score", "qty_score", "value_score"]
)

hybrid_tbl = hybrid_weights(
    weight_dict,
    priority_weights_tbl,
    alpha=0.6
)

w_c = hybrid_tbl["consumer_score"]
w_q = hybrid_tbl["qty_score"]
w_v = hybrid_tbl["value_score"]

print("\n📊 Summary (Table) Entropy Weights:")
print(f"Consumer Weight : {w_c:.4f}")
print(f"Quantity Weight : {w_q:.4f}")
print(f"Value Weight    : {w_v:.4f}")

# Compute new combined score
summary_df["combined_score"] = (
    w_c * summary_df["consumer_score"] +
    w_q * summary_df["qty_score"] +
    w_v * summary_df["value_score"]
)

# ✅ AGGREGATE TO SUBCLASS LEVEL (FINAL FIX)
summary_df = summary_df.groupby(
    ["store", "level", "department", "subclass"]
).agg({
    "consumer_score": "mean",
    "qty_score": "mean",
    "value_score": "mean",
    "combined_score": "mean"
}).reset_index()

# ✅ recreate zone_key for compatibility
summary_df["zone_key"] = summary_df["subclass"]


summary_df["department_avg"] = summary_df.groupby("department")["combined_score"].transform("mean")

summary_df["relative_performance"] = (
    summary_df["combined_score"] /
    summary_df["department_avg"].replace(0, np.nan)
).round(3)

# =========================
# ADVANCED RECOMMENDATION ENGINE
# =========================

print("\nGenerating advanced recommendation insights...")

recommendations = []

# Group by ZONE + DEPARTMENT (your constraint)
grouped = summary_df.groupby(["department"])

for dept, df in grouped:

    avg_score = df["combined_score"].mean()

    for i, row in df.iterrows():

        score = row["combined_score"]

        # Compare within SAME zone + SAME department
        if score >= avg_score:

            action = "Retain current placement (top performer in zone)"
            priority = "Maintain"

        elif score >= avg_score * 0.8:

            action = "Improve visibility within same zone (eye-level / front)"
            priority = "Moderate"

        elif score >= avg_score * 0.5:

            action = "Re-merchandise within same zone (better adjacency)"
            priority = "High"

        else:

            action = "Replace with stronger subclass within same department & zone"
            priority = "Critical"

        recommendations.append({
            "store": store,
            "department": dept,
            "zone": "department_level",
            "subclass": row["subclass"],
            "combined_score": score,
            "zone_avg": avg_score,
            "suggested_action": action,
            "priority": priority
        })

recommendation_df = pd.DataFrame(recommendations)

recommendation_df.to_csv(
    save("advanced_zone_recommendations.csv"),
    index=False
)

print("✅ Advanced recommendation file generated")

print("\nTraining ML opportunity model...")

from sklearn.ensemble import RandomForestRegressor

summary_df = summary_df.dropna()

features = summary_df[[
    "consumer_score",
    "qty_score",
    "value_score"
]]

# Opportunity = traffic minus sales strength
summary_df["opportunity_target"] = (
    summary_df["consumer_score"] *
    (1 - ((summary_df["qty_score"] + summary_df["value_score"]) / 2))
)

target = summary_df["opportunity_target"]

if len(summary_df) < 10:

    print("⚠ Not enough data for ML model")

else:

    model = RandomForestRegressor(
        n_estimators=150,
        max_depth=4,
        random_state=42
    )

    model.fit(features, target)

    summary_df["Predicted Opportunity"] = model.predict(features)

    def opportunity_class(x):
        if x > 0.2:
            return "High Opportunity"
        elif x > 0:
            return "Moderate Opportunity"
        else:
            return "Low Opportunity"

    summary_df["ML Recommendation"] = summary_df["Predicted Opportunity"].apply(opportunity_class)

    summary_df.to_csv(
        save("ml_zone_predictions.csv"),
        index=False
    )

    print("✅ ML opportunity model generated")

# =========================
# PERFORMANCE RANKING
# =========================

summary_df["Performance Rank"] = summary_df["combined_score"].rank(
    ascending=False,
    method="dense"
)

summary_df["Performance Percentile"] = summary_df["combined_score"].rank(
    pct=True,
    ascending=True
)

print("\nGenerating digital twin performance map...")

plt.figure(figsize=(8,14))
plt.imshow(img)

for z in zones2:

    percentile_series = summary_df.loc[
    summary_df["subclass"] == z["key"],
    "Performance Percentile"
]

    if percentile_series.empty:
        continue
    
    percentile = percentile_series.mean()

    if percentile >= 0.66:
        color = "green"
    elif percentile >= 0.33:
        color = "yellow"
    else:
        color = "red"

    plt.gca().add_patch(
        plt.Rectangle(
            (z["x1"], z["y1"]),
            z["x2"] - z["x1"],
            z["y2"] - z["y1"],
            fill=False,
            edgecolor=color,
            linewidth=4
        )
    )

plt.axis("off")

plt.savefig(
    save("digital_twin_performance_map.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("✅ Digital twin performance map generated")

# =========================
# STANDARDIZE COLUMN NAMES (MATCH PLANOWISE DATA)
# =========================

summary_df = summary_df.rename(columns={
    "store": "Location Name",
    "level": "Level",
    "zone_key": "Sales Zone Key",
    "consumer_score": "Consumer Score",
    "qty_score": "Qty Score",
    "value_score": "Value Score",
    "combined_score": "Combined Score"
})

# =========================
# RECOMMENDED ZONE MODEL (FIXED LOGIC)
# =========================

summary_df["Opportunity Score"] = (
    summary_df["Consumer Score"] -
    ((summary_df["Qty Score"] + summary_df["Value Score"]) / 2)
)

# Normalize to 0–1
min_opp = summary_df["Opportunity Score"].min()
max_opp = summary_df["Opportunity Score"].max()

if max_opp - min_opp == 0:
    summary_df["Opportunity Score"] = 0
else:
    summary_df["Opportunity Score"] = (
        (summary_df["Opportunity Score"] - min_opp) /
        (max_opp - min_opp)
    )

def recommend_zone(row):

    perf = row["Performance Percentile"]
    opp = row["Opportunity Score"]

    

    # Prime: strong performer (top categories)
    if perf >= 0.7:
        return "Prime Zone"

    # Destination: high opportunity (even if low performance)
    elif opp >= 0.6:
        return "Destination Zone"

    # Opportunity Zone: mid performers
    elif perf >= 0.4:
        return "Opportunity Zone"

    # Dead Zone: weak + low opportunity
    else:
        return "Dead Zone"


summary_df["Recommended Zone"] = summary_df.apply(
    recommend_zone,
    axis=1
)

dept_zone_df = summary_df.groupby("department").agg({
    "Combined Score": "mean",
    "Opportunity Score": "mean"
}).reset_index()

def dept_zone(row):

    if row["Combined Score"] >= 0.7:
        return "Prime Zone"
    elif row["Opportunity Score"] >= 0.6:
        return "Destination Zone"
    elif row["Combined Score"] >= 0.4:
        return "Opportunity Zone"
    else:
        return "Dead Zone"

dept_zone_df["Department Zone"] = dept_zone_df.apply(dept_zone, axis=1)
# =========================
# OPPORTUNITY SCORE
# =========================

expected_cols = [
    "Location Name",
    "Level",
    "Sales Zone Key",
    "Consumer Score",
    "Qty Score",
    "Value Score",
    "Combined Score",
    "Performance Rank",
    "Performance Percentile",
    "Recommended Zone",
    "Opportunity Score",
    "Demand Gap",
    "Priority Score"
]

summary_df["Consumer Score"] = summary_df["Consumer Score"].round(4)
summary_df["Qty Score"] = summary_df["Qty Score"].round(4)
summary_df["Value Score"] = summary_df["Value Score"].round(4)
summary_df["Combined Score"] = summary_df["Combined Score"].round(4)

summary_df["Performance Percentile"] = summary_df["Performance Percentile"].round(3)
summary_df["Opportunity Score"] = summary_df["Opportunity Score"].round(4)

summary_df["Demand Gap"] = (
    summary_df["Consumer Score"] -
    summary_df["Value Score"]
)

summary_df["Priority Score"] = (
    summary_df["Opportunity Score"] *
    (1 - summary_df["Performance Percentile"])
)

rec_unique = recommendation_df.drop_duplicates(subset=["subclass"])

summary_df = summary_df.merge(
    rec_unique[["subclass", "suggested_action", "priority"]],
    on="subclass",
    how="left"
)

summary_df["Weight Consumer"] = w_c
summary_df["Weight Quantity"] = w_q
summary_df["Weight Value"] = w_v

# original file (unchanged)
csv_path = save(f"{store}_zone_summary_tableau.csv")
summary_df.to_csv(csv_path, index=False)

# =========================
# MASTER FILES (NEW — NON-BREAKING)
# =========================
master_metrics = "master_zone_summary.csv"

expected_cols = [
    "Location Name",
    "Level",
    "Sales Zone Key",
    "Consumer Score",
    "Qty Score",
    "Value Score",
    "Combined Score",
    "Performance Rank",
    "Performance Percentile",
    "Recommended Zone",
    "Opportunity Score",
    "Demand Gap",
    "Priority Score"
]

summary_df["Hierarchy Key"] = (
    summary_df["department"].astype(str) + " > " +
    summary_df["subclass"].astype(str)
)

if os.path.exists(master_metrics):

    existing = pd.read_csv(master_metrics)

    if set(expected_cols).issubset(existing.columns):

        same_store = existing["Location Name"].astype(str).str.strip().str.lower() == store.strip().lower()
        same_level = existing["Level"].astype(str).str.strip().str.lower() == level_name.strip().lower()

        same_zone = (
            existing["Sales Zone Key"].astype(str).isin(summary_df["Sales Zone Key"].astype(str)) &
            existing["Location Name"].astype(str).str.strip().str.lower().eq(store.strip().lower()) &
            existing["Level"].astype(str).str.strip().str.lower().eq(level_name.strip().lower())
        )

        existing = existing[~(same_store & same_level & same_zone)]

        merged = pd.concat([existing[expected_cols], summary_df[expected_cols]], ignore_index=True)

    else:

        merged = summary_df[expected_cols].copy()

    merged.to_csv(master_metrics, index=False)

else:

    summary_df[expected_cols].to_csv(master_metrics, index=False)
 
# =========================
# EXPORT WEIGHTS (FINAL POSITION)
# =========================

weights_df = pd.DataFrame({
    "Metric": ["Consumer", "Quantity", "Value"],
    "Heatmap Weight": [w_c_hm, w_q_hm, w_v_hm],
    "Table Weight": [w_c, w_q, w_v]
})

weights_df.to_csv(save("entropy_weights.csv"), index=False)

print("\n✅ Entropy weights exported (entropy_weights.csv)")