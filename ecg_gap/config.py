"""Constants, class map and record split."""

FS = 360                    # Hz, target sampling rate
PRE_R, POST_R = 90, 180     # window around the R-peak, in samples
BEAT_LEN = PRE_R + POST_R   # 270 samples = 0.75 s
SEED = 42

# AAMI EC57 classes from MIT-BIH annotation symbols. Class Q (paced, unclassifiable)
# counts as a beat when RR intervals are measured, but is not trained or scored:
# DS2 holds only 7 such beats.
CLASSES = ["N", "S", "V", "F"]
AAMI = {"N": 0, "L": 0, "R": 0, "e": 0, "j": 0,
        "A": 1, "a": 1, "J": 1, "S": 1,
        "V": 2, "E": 2,
        "F": 3,
        "/": 4, "f": 4, "Q": 4}

# de Chazal et al. (2004) record split. Paced records 102, 104, 107 and 217 are left out.
DS1 = ("101 106 108 109 112 114 115 116 118 119 122 124 "
       "201 203 205 207 208 209 215 220 223 230").split()
DS2 = ("100 103 105 111 113 117 121 123 200 202 210 212 "
       "213 214 219 221 222 228 231 232 233 234").split()
