import pandas as pd
import folium
import requests

# Load station metadata
df = pd.read_csv("data/raw/metadata_indofloods.csv")

df["Latitude"] = pd.to_numeric(df["Latitude"], errors="coerce")
df["Longitude"] = pd.to_numeric(df["Longitude"], errors="coerce")

df = df.dropna(subset=["Latitude", "Longitude"])

# Create map
m = folium.Map(
    location=[22.5, 79],
    zoom_start=5,
    tiles=None
)

# India boundary
url = "https://raw.githubusercontent.com/geohacker/india/master/state/india_state.geojson"

response = requests.get(url, timeout=30)
response.raise_for_status()

india = response.json()

folium.GeoJson(
    india,
    style_function=lambda feature: {
        "color": "black",
        "weight": 2,
        "fillColor": "#e8f0fe",
        "fillOpacity": 0.5
    }
).add_to(m)

# Add monitoring stations
for _, row in df.iterrows():

    folium.CircleMarker(
        location=[row["Latitude"], row["Longitude"]],
        radius=5,
        color="red",
        fill=True,
        fill_color="red",
        fill_opacity=1,
        tooltip=str(row["Station"])
    ).add_to(m)

# Save map
m.fit_bounds([[6, 68], [38, 98]])

m.save("reports/india_flood_map.html")

print("India map created successfully!")
print("Total red dots:", len(df))
