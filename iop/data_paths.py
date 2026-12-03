"""
Single place for the raw dataset location (2026-11-29: moved to the removable disk D:\\dataset).
Layout:  {DATA_ROOT}/AIHub/{train,val,test}/{images,labels_json}/{upper,lower}, {DATA_ROOT}/AIHub/metadata.json
         {DATA_ROOT}/IOP_compass/Patient_{n}/IOP_{Upper,Down}_{n}.{png,json}
Override with the environment variable CHAI_DATA_ROOT if the disk letter changes.
iop/csv/features_iop.csv stores image_path relative to IMAGE_BASE ("dataset\\IOP_compass\\...").
"""
import os
from pathlib import Path

DATA_ROOT = Path(os.environ.get("CHAI_DATA_ROOT", r"D:\dataset"))
AIHUB = DATA_ROOT / "AIHub"
IOP_COMPASS = DATA_ROOT / "IOP_compass"
IMAGE_BASE = DATA_ROOT.parent
