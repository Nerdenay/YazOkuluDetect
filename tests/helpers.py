"""Test yardımcıları: sentetik DICOM serileri ve NIfTI görüntüleri."""
import os

import numpy as np
import SimpleITK as sitk
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, CTImageStorage, generate_uid


def write_fake_series(folder, n_files=20, thickness=2.5, desc="", kernel="", rows=512,
                      modality="CT", orientation=(1, 0, 0, 0, 1, 0), image_type=("ORIGINAL", "PRIMARY", "AXIAL"),
                      protocol=""):
    """Anonim hash adlı dosyalardan oluşan sentetik bir CT serisi yazar (piksel verisi yok)."""
    os.makedirs(folder, exist_ok=True)
    uid = generate_uid()
    for i in range(n_files):
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = CTImageStorage
        meta.MediaStorageSOPInstanceUID = generate_uid()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        path = os.path.join(folder, f"{abs(hash((folder, i))) % 0xFFFFFF:06X}{i:02d}")
        ds = FileDataset(path, {}, file_meta=meta, preamble=b"\0" * 128)
        ds.Modality = modality
        ds.SeriesDescription = desc
        ds.ProtocolName = protocol
        ds.SliceThickness = thickness
        ds.ConvolutionKernel = kernel
        ds.Rows = rows
        ds.Columns = rows
        ds.PixelSpacing = [0.9, 0.9]
        ds.ImageOrientationPatient = list(orientation)
        ds.ImagePositionPatient = [0.0, 0.0, float(i) * thickness]
        ds.SeriesInstanceUID = uid
        ds.ImageType = list(image_type)
        ds.save_as(path, enforce_file_format=True)
    return folder


def make_image(shape_zyx, spacing=(1.0, 1.0, 1.0), fill=0, dtype=np.int16):
    arr = np.full(shape_zyx, fill, dtype=dtype)
    img = sitk.GetImageFromArray(arr)
    img.SetSpacing(spacing)
    return img


def write_label(path, arr_zyx, spacing=(1.0, 1.0, 1.0)):
    img = sitk.GetImageFromArray(arr_zyx.astype(np.uint8))
    img.SetSpacing(spacing)
    sitk.WriteImage(img, str(path))
    return str(path)

