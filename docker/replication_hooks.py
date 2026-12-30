"""Dataset and evaluation hooks, passed to the unmodified validation scripts by their own options.

--val-dataset-name     replication_hooks.SeededNyuv2   the authors' Nyuv2, limited to a list of images,
                                                       with a seed per image (the scripts set none)
--evaluation-function  replication_hooks.all_areas     the authors' evaluation functions, applied to every
                                                       evaluation area of one prediction and saved per image

The scripts repeat the whole diffusion for every evaluation area; here it is run once per setting.
"""
import csv
import os
import random
from argparse import Namespace
from os.path import exists, join

import cv2
import numpy
import scipy.interpolate
import torch
from scipy.spatial import Delaunay

from steeredmarigold import constants
from steeredmarigold.dataset import Nyuv2
from steeredmarigold.evaluate import mde_to_dc, mde_to_dc_only_gt_cropping

AREAS = {"608x448": (None, None), "408x248": (248, 408), "358x198": (198, 358)}
FIELDS = ["id", "table", "area", "abs_rel", "d1", "rms", "mae", "d2", "d3"]

_original_griddata = scipy.interpolate.griddata
_last = {"points": None, "triangulation": None}


def griddata_reusing_triangulation(points, values, xi, method="linear", fill_value=numpy.nan):
    """scipy's griddata, keeping the triangulation of the last call.

    Every steering step interpolates twice from the same points; the values are the same as without it.
    """
    if method != "linear":
        return _original_griddata(points, values, xi, method, fill_value=fill_value)
    if _last["points"] is None or not numpy.array_equal(points, _last["points"]):
        _last["triangulation"] = Delaunay(numpy.asarray(points, dtype=numpy.float64))
        _last["points"] = numpy.array(points, copy=True)
    return scipy.interpolate.LinearNDInterpolator(_last["triangulation"], values, fill_value=fill_value)(xi)


if os.environ.get("REUSE_TRIANGULATION", "1") == "1":
    scipy.interpolate.griddata = griddata_reusing_triangulation


def rows_path(output_dir):
    return join(output_dir, "per_image.csv")


class SeededNyuv2(Nyuv2):
    def __init__(self, path, subset, preprocessing, limit_size=None):
        super().__init__(path, "all", preprocessing, limit_size)
        wanted = [int(i) for i in os.environ["IMAGE_IDS"].split(",")]
        keep = [i - 1 for i in wanted]
        self._images = self._images[keep]
        self._depths = self._depths[keep]
        self._depths_raw = self._depths_raw[keep]
        self._ids = self._ids[keep]
        self._seed = int(os.environ.get("SEED", "0"))
        # limit the memory that PyTorch keeps in reserve, so that two processes leave room for others
        limit_gb = float(os.environ.get("GPU_MEMORY_GB", "0"))
        if limit_gb > 0:
            total = torch.cuda.get_device_properties(0).total_memory
            torch.cuda.set_per_process_memory_fraction(min(1.0, limit_gb * 1e9 / total))

    def __getitem__(self, index):
        seed = self._seed * 100000 + int(self._ids[index])
        random.seed(seed)
        torch.manual_seed(seed)
        return super().__getitem__(index)


def all_areas(args, item, prediction):
    if constants.LIDAR_METERS_FULL in item:
        erased = {}
        for area, (height, width) in AREAS.items():
            crop = Namespace(**{**vars(args), "eval_center_crop_height": height, "eval_center_crop_width": width})
            erased[area] = mde_to_dc_only_gt_cropping(crop, item, prediction)
        results = [("II", area, metrics) for area, metrics in erased.items()]
        if args.steering_factor is None:
            # plain Marigold uses the points only for scale and shift: Table I from the same prediction
            full = dict(item)
            full[constants.LIDAR_METERS] = item[constants.LIDAR_METERS_FULL]
            full[constants.LIDAR_METERS_MASK] = item[constants.LIDAR_METERS_FULL_MASK]
            results.append(("I", "608x448", mde_to_dc(args, full, prediction)))
    else:
        results = [("I", "608x448", mde_to_dc(args, item, prediction))]

    sample = item[constants.SAMPLE_ID]
    # 16-bit PNG: the prediction is in 0..1, rounding error at most 7.7e-6
    cv2.imwrite(join(args.output_dir, sample + ".png"), numpy.round(prediction * 65535).astype(numpy.uint16))

    path = rows_path(args.output_dir)
    is_new = not exists(path)
    with open(path, "a", newline="") as file:
        writer = csv.DictWriter(file, FIELDS)
        if is_new:
            writer.writeheader()
        for table, area, metrics in results:
            writer.writerow({"id": sample, "table": table, "area": area, **{k: float(v) for k, v in metrics.items()}})
    return results[0][2]
