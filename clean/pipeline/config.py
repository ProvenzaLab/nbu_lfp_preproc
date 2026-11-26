"""Shared paths; source datasets are read-only, all computation stays in the repo."""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = PROJECT_ROOT / "pre"
WORK = ARCHIVE / "pipeline_work"
SOURCE_SPECTRA = WORK / "channel_spectra"
VISIT_SPECTRA = WORK / "visit_spectra"
FEATURES = WORK / "spectral_features"
STIMULATION = WORK / "stimulation"
PUBLICATION = WORK / "publication"
FIGURES = PROJECT_ROOT / "clean/analysis_results/figures"
REFERENCE = ARCHIVE / "clean"
OURA = REFERENCE / "oura_scores.pkl"
SLEEP_ONSET = REFERENCE / "trbd001_nbu_sleep_onset.pkl"
MADRS = REFERENCE / "TRBD Programming Videos(TRBD001).csv"
MAPPING = REFERENCE / "NBU_file_path_date_mapping.csv"
WORKBOOK = ARCHIVE / "supplementary_tables.xlsx"
NBU_ROOT = Path(os.environ.get("NBU_DATA_ROOT", "/mnt/projectworlds/TRBD-53761/TRBD001/NBU"))
JSON_ROOT = Path(os.environ.get("NBU_JSON_ROOT", "/mnt/datalake/TRBD-53761/TRBD001/LFP/R"))
