"""Invented DICOM files for tests (no real records): tiny images with an optional posture code."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def write_dicom(path: Path, meaning: str | None = "ERECT", value: str | None = None,
                empty_sequence: bool = False) -> Path:
    """Write a 4x4 DICOM file. ``meaning``/``value`` fill PatientOrientationCodeSequence[0];
    both None leaves the sequence out (or empty if ``empty_sequence``)."""
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.sequence import Sequence
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.1.1"  # digital X-ray
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = Dataset()
    ds.file_meta = meta
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.PatientID = "fx"
    if meaning is not None or value is not None:
        item = Dataset()
        item.CodingSchemeDesignator = "SRT"
        if value is not None:
            item.CodeValue = value
        if meaning is not None:
            item.CodeMeaning = meaning
        ds.PatientOrientationCodeSequence = Sequence([item])
    elif empty_sequence:
        ds.PatientOrientationCodeSequence = Sequence([])
    ds.Rows, ds.Columns = 4, 4
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 12, 11, 0
    ds.PixelData = np.zeros((4, 4), dtype=np.uint16).tobytes()
    ds.save_as(path, enforce_file_format=True)
    return path
