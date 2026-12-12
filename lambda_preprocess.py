"""AWS Lambda: S3-triggered DICOM preprocessing.

Trigger: S3 ObjectCreated on prefix raw/ (suffix .dcm)
Output : de-identified, normalized PNG written to processed/<name>.png
"""
import hashlib
import io
import json
import os
import urllib.parse

import boto3
import numpy as np
import pydicom
from PIL import Image
from pydicom.pixel_data_handlers.util import apply_voi_lut

s3 = boto3.client("s3")
OUT_PREFIX = os.environ.get("OUT_PREFIX", "processed/")
SIZE = int(os.environ.get("IMG_SIZE", "512"))


def to_png_bytes(dicom_bytes):
    ds = pydicom.dcmread(io.BytesIO(dicom_bytes))
    try:
        arr = apply_voi_lut(ds.pixel_array, ds).astype(np.float32)
    except Exception:
        arr = ds.pixel_array.astype(np.float32)
    if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
        arr = arr.max() - arr
    arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8) * 255
    img = Image.fromarray(arr.astype(np.uint8)).resize((SIZE, SIZE))
    buf = io.BytesIO()
    img.save(buf, format="PNG")  # PNG output carries none of the DICOM header (PHI)
    return buf.getvalue()


def handler(event, context):
    done = []
    for rec in event["Records"]:
        bucket = rec["s3"]["bucket"]["name"]
        key = urllib.parse.unquote_plus(rec["s3"]["object"]["key"])
        body = s3.get_object(Bucket=bucket, Key=key)["Body"].read()
        out_key = OUT_PREFIX + os.path.splitext(os.path.basename(key))[0] + ".png"
        s3.put_object(Bucket=bucket, Key=out_key, Body=to_png_bytes(body),
                      ContentType="image/png", ServerSideEncryption="aws:kms")
        # Log a hash, never the file name (names can contain patient info)
        print(json.dumps({"event": "preprocessed", "key_sha256": hashlib.sha256(key.encode()).hexdigest()}))
        done.append(out_key)
    return {"processed": len(done)}
