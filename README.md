# Traffic Volume Prediction 

Predict hourly traffic volume on Interstate 94 (Minneapolis–St Paul, USA)
from time, weather and holiday information.

## Problem
Traffic planners need to know when roads will be busy, so they can schedule
roadworks, plan staffing and warn drivers. This project predicts the number
of cars per hour from the date, time, weather and holidays.

## Business questions (answered in `notebooks/01_EDA.ipynb`)
1. **Peak hours:** weekdays peak at 7 AM (~6,000 cars/hour) and 4 PM (~6,200);
   weekends have no rush hour and peak around midday (~4,400).
2. **Holidays:** traffic is about 23% lower on holiday dates.
3. **Weather:** its effect is mixed up with time of day (e.g. fog is more
   common at night); the model needs time and weather features together.
4. **Seasons:** slightly higher in late spring and summer, lower in winter.

## Dataset
- **Source:** UCI Machine Learning Repository, *Metro Interstate Traffic Volume*
- **Size:** 48,204 hourly records, 9 columns, October 2012 – September 2018
- **Target:** `traffic_volume` (cars per hour, westbound I-94)
- **Licence:** CC BY 4.0. Credit: Hogue, J. (2019). Metro Interstate Traffic
  Volume [Dataset]. UCI Machine Learning Repository.

## Data pipeline (Week 2)
`src/data_pipeline.py` turns the raw data into a clean dataset:

1. Removes 17 exact duplicate rows
2. Marks impossible values as missing (temperature below 200 K, rain above 100 mm/hour)
3. Spreads holiday labels from midnight to the whole day and adds `is_holiday`
4. Keeps one row per hour (averages numbers, keeps the first weather label)
5. Fills missing values: temperature by time interpolation, rain/snow/clouds with 0
6. Removes hours with zero traffic (counter failures)
7. Reports timeline gaps (not filled, to avoid inventing data)

Result: 40,573 clean hourly rows saved to `data/processed/traffic_clean.csv`.

## Limitations
- One monitoring station in the USA; not valid for other roads or countries.
- Models will be evaluated with a time-based split, not a random split.

## Project structure
```
traffic-volume-prediction/
├── data/raw/            # Raw dataset
├── notebooks/           # 01_EDA.ipynb
├── requirements.txt
└── README.md
```

## How to run
```bash
# 1. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # Mac/Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the data pipeline (raw -> clean data)
python src/data_pipeline.py

# 4. Open the EDA notebook
jupyter notebook notebooks/01_EDA.ipynb
```

## Project structure
```
traffic-volume-prediction/
├── data/
│   ├── raw/             # Raw dataset (in Git)
│   └── processed/       # Clean dataset (created by the pipeline, not in Git)
├── notebooks/           # 01_EDA.ipynb
├── src/
│   └── data_pipeline.py # Raw -> clean data
├── requirements.txt
└── README.md
```

## Progress
- [x] Week 1: EDA and project scoping
- [x] Week 2: Reproducible data pipeline
- [ ] Week 3: Feature engineering and data versioning
