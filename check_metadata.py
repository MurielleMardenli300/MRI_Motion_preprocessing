import pydicom

com_4 = "/home/rayan/Desktop/MOTION_PROJECT/chum_data/VOLONTAIRES_2026/COMODO_2605/study/bTFE_2Dnav_1_801/IM-0039-0001.dcm"
com_5 = "/home/rayan/Desktop/MOTION_PROJECT/chum_data/VOLONTAIRES_2026/COMODO_2604/study/bTFE_2Dnav_1_1001/IM-0031-0001.dcm"

dyn_path = "/home/rayan/Desktop/MOTION_PROJECT/chum_data/VOLONTAIRES_2026/COMODO_2601/study/bTFE_2Dnav_1_801/IM-0004-0001.dcm"

ds = pydicom.dcmread(com_5, stop_before_pixels=True, force=True)
for tag in ("MRAcquisitionType", "SliceThickness", "SpacingBetweenSlices", "NumberOfFrames",
            "Rows", "Columns", "PixelSpacing", "ScanningSequence", "SequenceVariant",
            "ScanOptions", "SeriesDescription", "ProtocolName"):
    print(f"{tag:22s} {ds.get(tag, '-')}")