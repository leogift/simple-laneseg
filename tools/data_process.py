import json
import pickle

import numpy as np
from tqdm import tqdm
from shapely.geometry import LineString

try:
    # Upstream OpenLane-V2 helper; plain json/pickle under the hood (see
    # openlanev2/centerline/io/io.py). Kept as an optional dependency so this
    # script also runs in the torch/mmcv env used by the rest of tools/.
    from openlanev2.lanesegment.io import io
except ImportError:  # pragma: no cover - exercised on machines without openlanev2
    class _IO:
        @staticmethod
        def json_load(path):
            with open(path, 'r') as f:
                return json.load(f)

        @staticmethod
        def pickle_dump(path, obj):
            with open(path, 'wb') as f:
                pickle.dump(obj, f)

    io = _IO()

"""
This script is used to collect the data from the original OpenLane-V2 dataset.
The results will be saved in OpenLane-V2 folder.
The main difference between this script and the original one is that we don't interpolate the points for ped crossing and road bouadary.

The collect/prepare helpers are also imported by
tools/prepare_openlane_v2_subset_2to8.py, which re-splits a partially extracted
image shard while keeping this file's interpolation exactly.
"""

def _fix_pts_interpolate(curve, n_points):
    ls = LineString(curve)
    distances = np.linspace(0, ls.length, n_points)
    curve = np.array([ls.interpolate(distance).coords[0] for distance in distances], dtype=np.float32)
    return curve

def prepare_frame(frame : dict, n_points : dict) -> dict:
    """Convert one upstream ``*-ls.json`` frame into its pickled form."""
    for k, v in frame['pose'].items():
        frame['pose'][k] = np.array(v, dtype=np.float64)
    for camera in frame['sensor'].keys():
        for para in ['intrinsic', 'extrinsic']:
            for k, v in frame['sensor'][camera][para].items():
                frame['sensor'][camera][para][k] = np.array(v, dtype=np.float64)

    if 'annotation' not in frame:
        return frame

    # NOTE: We don't interpolate the points for ped crossing and road bouadary.
    for i, area in enumerate(frame['annotation']['area']):
        frame['annotation']['area'][i]['points'] = np.array(area['points'], dtype=np.float32)
    for i, lane_segment in enumerate(frame['annotation']['lane_segment']):
        frame['annotation']['lane_segment'][i]['centerline'] = _fix_pts_interpolate(np.array(lane_segment['centerline']), n_points['centerline'])
        frame['annotation']['lane_segment'][i]['left_laneline'] = _fix_pts_interpolate(np.array(lane_segment['left_laneline']), n_points['left_laneline'])
        frame['annotation']['lane_segment'][i]['right_laneline'] = _fix_pts_interpolate(np.array(lane_segment['right_laneline']), n_points['right_laneline'])
    for i, traffic_element in enumerate(frame['annotation']['traffic_element']):
        frame['annotation']['traffic_element'][i]['points'] = np.array(traffic_element['points'], dtype=np.float32)
    frame['annotation']['topology_lsls'] = np.array(frame['annotation']['topology_lsls'], dtype=np.int8)
    frame['annotation']['topology_lste'] = np.array(frame['annotation']['topology_lste'], dtype=np.int8)
    return frame


def collect_records(records : list, out_path : str, n_points : dict,
                    desc : str = 'collecting') -> dict:
    """Collect ``(identifier, frame_path)`` pairs into one pickle.

    ``identifier`` is the pickled meta key, normally
    ``(split, segment_id, timestamp)``. Keeping the path explicit lets a caller
    re-split frames that live under the *original* split directory.
    """
    meta = {}
    for identifier, frame_path in tqdm(records, desc=desc, ncols=100):
        meta[identifier] = prepare_frame(io.json_load(frame_path), n_points)
    io.pickle_dump(out_path, meta)
    return meta


def collect(root_path : str, data_dict : dict, collection : str, n_points : dict) -> None:

    records = []
    for split, segment_ids in data_dict.items():
        for segment_id, timestamps in segment_ids.items():
            for timestamp in timestamps:
                timestamp = timestamp.split('.')[0]
                records.append((
                    (split, segment_id, timestamp),
                    f'{root_path}/{split}/{segment_id}/info/{timestamp}-ls.json',
                ))

    collect_records(records, f'{root_path}/{collection}.pkl', n_points,
                    desc=f'collecting {collection}')

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default='data/OpenLane-V2',
                        help='OpenLane-V2 root containing train/val/test and '
                             'the data_dict json')
    parser.add_argument('--data-dict', default='data_dict_subset_A.json',
                        help='split json inside --root (the 300 MB sample '
                             'uses data_dict_example.json)')
    parser.add_argument('--subset', default=None,
                        help='output prefix; defaults to the json stem')
    args = parser.parse_args()

    root_path = args.root
    file = f'{root_path}/{args.data_dict}'
    subset = args.subset or args.data_dict.replace('.json', '')
    for split, segments in io.json_load(file).items():
        collect(
            root_path,
            {split: segments},
            f'{subset}_{split}_lanesegnet',
            n_points={
                'centerline': 10,
                'left_laneline': 10,
                'right_laneline': 10
            },
        )
