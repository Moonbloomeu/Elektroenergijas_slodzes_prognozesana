"""
STEP 1 - Merge the raw files into ONE csv file.

Input  (asked from the user):
    - one or more ENTSO-E power load csv files (actual load + day-ahead predicted load, hourly),
      for example one file per year. The time can be in UTC or in Latvian time (EET/EEST).
      It is converted to UTC here, because the ERA5 weather data is always in UTC.
    - the ERA5 weather NetCDF (.nc) files of Latvia (any number of them)
Output:
    merged_data.csv  with the columns
    time, actual_load, day_ahead_load, temperature, wind_speed, solar_radiation
"""

import os

import numpy as np
import pandas as pd
import xarray as xr

OUTPUT_FILE = "merged_data.csv"  # uniform name used by the next scripts

# Column names in the ENTSO-E load csv. The time column is called 'MTU (UTC)' or
# 'MTU (EET/EEST)' depending on the time zone chosen at download, so it is found by its start.
ACTUAL_COLUMN = "Actual Total Load (MW)"
DAY_AHEAD_COLUMN = "Day-ahead Total Load Forecast (MW)"

# Time zones that can be written in the time column name
ZONES = {"UTC": "UTC", "EET/EEST": "Europe/Riga"}
# On the two clock-change days ENTSO-E writes the zone into some times, e.g. '26/10/2025 03:00 (EEST)'.
# Hours from UTC for each zone name:
UTC_OFFSETS = {"EET": 2, "EEST": 3}


def ask_for_file(prompt):
    """Keep asking until the user types the name of a file that exists.
    Returns an empty text if the user just presses Enter."""
    while True:
        name = input(prompt).strip()
        if name == "" or os.path.isfile(name):
            return name
        print(f"  File '{name}' was not found, please try again.")


def ask_for_files(what):
    """Ask for any number of files, one at a time (at least one is required).
    The user presses Enter on an empty line when all files have been entered."""
    files = []
    while True:
        name = ask_for_file(f"{what} {len(files) + 1}: ")
        if name != "":
            files.append(name)
        elif files:
            return files
        else:
            print("  Please enter at least one file.")


def load_power_file(path):
    """Read the actual load and the day-ahead predicted load from one ENTSO-E file.
    The times are returned in UTC, whatever time zone the file was downloaded in."""
    df = pd.read_csv(path)

    # Find the time column and the time zone written in its name, e.g. 'MTU (EET/EEST)'
    time_columns = [c for c in df.columns if c.startswith("MTU")]
    if not time_columns:
        raise SystemExit(f"'{path}': no time column (a column whose name starts with 'MTU') was found.")
    time_column = time_columns[0]
    zone = time_column[time_column.find("(") + 1: time_column.find(")")]
    if zone not in ZONES:
        raise SystemExit(f"'{path}': the time zone '{zone}' is not supported. "
                         f"Download the file with the time in UTC or EET/EEST.")

    # The time column looks like '01/01/2025 00:00 - 01/01/2025 01:00'.
    # Only the start of the period (the text before ' - ') is kept. On the clock-change days
    # the start can also carry a zone, e.g. '30/03/2025 02:00 (EET)', which is split off here.
    start = df[time_column].str.split(" - ").str[0]
    parts = start.str.extract(r"^(\d\d/\d\d/\d{4} \d\d:\d\d)(?: \((\w+)\))?")
    local = pd.to_datetime(parts[0], format="%d/%m/%Y %H:%M")

    if zone == "UTC":
        utc = local
    else:
        # Times that have a zone written in them are converted exactly with that zone ...
        exact = local - pd.to_timedelta(parts[1].map(UTC_OFFSETS).astype(float), unit="h")
        # ... all other times with the normal rules of the time zone (summer and winter time)
        normal = (local.dt.tz_localize(ZONES[zone], ambiguous="NaT", nonexistent="NaT")
                       .dt.tz_convert("UTC").dt.tz_localize(None))
        utc = exact.fillna(normal)

    if utc.isna().any():
        raise SystemExit(f"'{path}': {int(utc.isna().sum())} times could not be converted to UTC.")

    power = pd.DataFrame({
        "time": utc,
        "actual_load": pd.to_numeric(df[ACTUAL_COLUMN], errors="coerce"),
        "day_ahead_load": pd.to_numeric(df[DAY_AHEAD_COLUMN], errors="coerce"),
    })
    return power.set_index("time")


def load_power_files(paths):
    """Read several power load files (for example one per year) into ONE hourly table."""
    power = pd.concat([load_power_file(p) for p in paths])

    # Files can overlap (for example both contain 1 January): keep every time only once
    power = power[~power.index.duplicated(keep="first")].sort_index()

    # Newer ENTSO-E data can be given every 15 minutes: average it to hourly values.
    # Hourly data stays unchanged. Hours that are missing become empty rows, which are
    # dropped at the end of this script.
    return power.resample("h").mean()


def load_weather_file(path):
    """Read one ERA5 NetCDF file and return one weather value per hour for all of Latvia.
    Only the variables that are present in the file are used:
        t2m  (temperature),  u10 + v10  (the 2 wind components),  ssrd  (solar radiation)"""
    ds = xr.open_dataset(path)

    # Recent ERA5 downloads can contain an 'expver' dimension (final and preliminary data side
    # by side, each one empty where the other has values). Averaging it away keeps the real values.
    if "expver" in ds.dims:
        ds = ds.mean(dim="expver")

    # Wind speed with the Pythagorean theorem, calculated for every grid point
    if "u10" in ds and "v10" in ds:
        ds["wind_speed"] = np.sqrt(ds["u10"] ** 2 + ds["v10"] ** 2)

    # The weather is given on a grid over Latvia -> take the average of all grid points
    df = ds.mean(dim=["latitude", "longitude"]).to_dataframe().reset_index()
    time_col = "valid_time" if "valid_time" in df.columns else "time"
    df.index = pd.to_datetime(df[time_col])

    columns = {}
    if "t2m" in df:
        columns["temperature"] = df["t2m"] - 273.15  # Kelvin -> degrees Celsius
    if "wind_speed" in df:
        columns["wind_speed"] = df["wind_speed"]  # m/s
    for name in ("ssrd", "ssr"):
        if name in df:
            # ERA5 gives the energy collected during the hour (J/m2). Divide by the
            # 3600 seconds of an hour to get the average power in W/m2.
            solar = df[name] / 3600.0
            # ERA5 accumulations cover the hour BEFORE their time stamp, so move them
            # back by 1 hour to match the load data (which is stamped at the hour start)
            columns["solar_radiation"] = solar.shift(freq=pd.Timedelta(hours=-1))
            break
    return pd.DataFrame(columns)


# ---------------------------------------------------------------- main program
print("Enter the power load csv files one at a time (for example one file per year).")
print("Press Enter on an empty line when you have entered them all.")
power_files = ask_for_files("Power load file")

print("\nNow enter the weather .nc files one at a time.")
print("Press Enter on an empty line when you have entered them all.")
weather_files = ask_for_files("Weather file")

power = load_power_files(power_files)

# Put all weather files together. The files may hold different periods (e.g. one file per year)
# or different variables (e.g. temperature + wind, and solar radiation). Grouping
# by time and averaging joins them correctly in both cases.
print("\nWhat each weather file contains (check that the periods are the ones you expect):")
weather_parts = []
for f in weather_files:
    part = load_weather_file(f)
    print(f"  {os.path.basename(f)}: {part.index.min()} -> {part.index.max()} "
          f"({len(part)} hours) | {', '.join(part.columns)}")
    weather_parts.append(part)
weather = pd.concat(weather_parts).groupby(level=0).mean()

if "solar_radiation" not in weather.columns:
    print("\nWARNING: none of the weather files contains solar radiation (ssrd).")
    print("         ERA5 stores it in a separate 'accum' file. Run this script again and")
    print("         add that file too, or continue without solar radiation.")

# Join load + weather on the hour and drop every hour that has a missing value
merged = power.join(weather, how="inner").dropna()
merged.index.name = "time"

if merged.empty:
    raise SystemExit("\nNo hour has both load and weather data. Check that the load files and the "
                     "weather files cover the same years.")

# Where does the data run out? Hours per month in the load data, in the weather data and in
# the merged result (a month has 672-744 hours). A month that is short in the merged column
# is short in one of the other two columns too, which shows where the data is missing.
def hours_per_month(table):
    table = table.dropna()
    return table.groupby(table.index.to_period("M")).size()


coverage = pd.DataFrame({"load": hours_per_month(power), "weather": hours_per_month(weather),
                         "merged": hours_per_month(merged)}).fillna(0).astype(int)
coverage = coverage.loc[merged.index.min().to_period("M"):merged.index.max().to_period("M")]
print("\nHours per month (load / weather = hours where ALL their columns have a value):")
print(coverage.to_string())

incomplete = coverage[coverage["merged"] < 0.95 * np.asarray(coverage.index.days_in_month) * 24]
if len(incomplete) > 0:
    print(f"\nWARNING: {len(incomplete)} month(s) have less than 95 % of their hours: "
          + ", ".join(str(month) for month in incomplete.index))
    print("         Look at the 'load' and 'weather' columns above to see which data is missing,")
    print("         and at the periods printed for each weather file.")

merged.to_csv(OUTPUT_FILE)
print(f"\nSaved {len(merged)} hourly rows to '{OUTPUT_FILE}' (the load files cover {len(power)} hours)")
print(f"Period: {merged.index.min()}  ->  {merged.index.max()}  (UTC)")
print("\nRows per year (a full year has 8760, or 8784 in a leap year):")
print(merged.groupby(merged.index.year).size().to_string())
print()
print(merged.head())
