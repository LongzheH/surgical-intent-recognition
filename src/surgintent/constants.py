"""Label space and physical constants shared across the project.

All directions are expressed in the TCP (tool center point) frame.
"""

CLASS_NAMES = ["STOP", "X-", "X+", "Y-", "Y+", "Z-", "Z+"]
NUM_CLASSES = len(CLASS_NAMES)
STOP = 0

# Recording folders are named after the commanded TCP direction.
FOLDER_TO_LABEL = {"X+": 2, "X-": 1, "Y+": 4, "Y-": 3, "Z+": 6, "Z-": 5}
FOLDERS = list(FOLDER_TO_LABEL.keys())

# Unit vectors of each direction class (index = label id).
CLASS_UNIT_VECTORS = {
    1: (-1.0, 0.0, 0.0),
    2: (1.0, 0.0, 0.0),
    3: (0.0, -1.0, 0.0),
    4: (0.0, 1.0, 0.0),
    5: (0.0, 0.0, -1.0),
    6: (0.0, 0.0, 1.0),
}

FEATURE_NAMES = ["Fx", "Fy", "Fz", "Mx", "My", "Mz"]
CSV_FEATURE_COLUMNS = [f"Wrench{i}" for i in range(1, 7)]
CSV_LABEL_COLUMN = "Direction"

# Threshold (N) used when the dataset was labelled: a frame whose |Fx|,|Fy|,|Fz|
# are all below this value is labelled STOP.
LABEL_FORCE_THRESHOLD = 0.5

# Nominal sampling rate of the KWR46A F/T sensor (Hz).
SAMPLE_RATE_HZ = 1000
