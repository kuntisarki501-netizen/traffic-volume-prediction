# Traffic Volume Prediction 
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

## Data quality issues found (to fix in Week 2)
- 17 exact duplicate rows; 7,629 repeated timestamps (only 40,575 unique hours)
- 2,588 gaps in the timeline; the largest is about 10 months (Aug 2014 – Jun 2015)
- 10 rows with temperature = 0 K; one rain value of 9,831.3 mm
- 2 hours with zero traffic
- Holiday labelled on only 61 rows (needs spreading to the whole day)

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
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
jupyter notebook notebooks/01_EDA.ipynb
```

## Progress
- [x] Week 1: EDA and project scoping
- [ ] Week 2: Reproducible data pipeline