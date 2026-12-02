import csv, numpy as np
rows = list(csv.DictReader(open("/home/rayan/Desktop/MOTION_PROJECT/chum_data/VOLONTAIRES_2026_recon_nav/COMODO_2601/bTFE_2Dnav_1_801/reconstruction_log.csv")))
src = np.array([[int(v) for v in r["source_slot_per_position_in_space"].split(";")] for r in rows])
same = (src[1:] == src[:-1]).mean(0)
print("share of frames where each position repeats the previous frame's slice:", same.round(2))
print("different images used per position:", [len(np.unique(c)) for c in src.T])