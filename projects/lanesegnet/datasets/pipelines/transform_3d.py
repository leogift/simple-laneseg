import json
import os

import numpy as np
from numpy import random
import mmcv
from mmdet.datasets.builder import PIPELINES
from mmcv.parallel import DataContainer as DC


@PIPELINES.register_module()
class PadMultiViewImageSame2Max(object):
    """Pad all cameras to the largest H/W, then to ``size_divisor``.

    The baseline uses one padding stage (``size_divisor=32``), so the padded
    size is the same for training and test; that constant is what lets the BEV
    LUT be baked once.
    """

    def __init__(self, size_divisor=None, pad_val=0):
        self.size_divisor = size_divisor
        self.pad_val = pad_val

    def _pad_img(self, results):
        """Pad images according to ``self.size``."""
        max_h = max([img.shape[0] for img in results['img']])
        max_w = max([img.shape[1] for img in results['img']])
        padded_img = [mmcv.impad(img, shape=(max_h, max_w), pad_val=self.pad_val) for img in results['img']]
        if self.size_divisor is not None:
            padded_img = [mmcv.impad_to_multiple(
                img, self.size_divisor, pad_val=self.pad_val) for img in padded_img]
        
        results['img'] = padded_img
        results['pad_shape'] = [img.shape for img in padded_img]
        results['pad_fixed_size'] = None
        results['pad_size_divisor'] = self.size_divisor

    def __call__(self, results):
        """Call function to pad images, masks, semantic segmentation maps.
        Args:
            results (dict): Result dict from loading pipeline.
        Returns:
            dict: Updated result dict.
        """
        self._pad_img(results)
        return results

    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'size_divisor={self.size_divisor}, '
        repr_str += f'pad_val={self.pad_val})'
        return repr_str


@PIPELINES.register_module()
class NormalizeMultiviewImage(object):
    """Normalize the image.
    Added key is "img_norm_cfg".
    Args:
        mean (sequence): Mean values of 3 channels.
        std (sequence): Std values of 3 channels.
        to_rgb (bool): Whether to convert the image from BGR to RGB,
            default is true.
    """

    def __init__(self, mean, std, to_rgb=True):
        self.mean = np.array(mean, dtype=np.float32)
        self.std = np.array(std, dtype=np.float32)
        self.to_rgb = to_rgb


    def __call__(self, results):
        """Call function to normalize images.
        Args:
            results (dict): Result dict from loading pipeline.
        Returns:
            dict: Normalized results, 'img_norm_cfg' key is added into
                result dict.
        """

        results['img'] = [mmcv.imnormalize(img, self.mean, self.std, self.to_rgb) for img in results['img']]
        results['img_norm_cfg'] = dict(
            mean=self.mean, std=self.std, to_rgb=self.to_rgb)
        return results

    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(mean={self.mean}, std={self.std}, to_rgb={self.to_rgb})'
        return repr_str


@PIPELINES.register_module()
class PhotoMetricDistortionMultiViewImage:
    """Apply photometric distortion to image sequentially, every transformation
    is applied with a probability of 0.5. The position of random contrast is in
    second or second to last.
    1. random brightness
    2. random contrast (mode 0)
    3. convert color from BGR to HSV
    4. random saturation
    5. random hue
    6. convert color from HSV to BGR
    7. random contrast (mode 1)
    8. randomly swap channels
    Args:
        brightness_delta (int): delta of brightness.
        contrast_range (tuple): range of contrast.
        saturation_range (tuple): range of saturation.
        hue_delta (int): delta of hue.
    """

    def __init__(self,
                 brightness_delta=32,
                 contrast_range=(0.5, 1.5),
                 saturation_range=(0.5, 1.5),
                 hue_delta=18):
        self.brightness_delta = brightness_delta
        self.contrast_lower, self.contrast_upper = contrast_range
        self.saturation_lower, self.saturation_upper = saturation_range
        self.hue_delta = hue_delta

    def __call__(self, results):
        """Call function to perform photometric distortion on images.
        Args:
            results (dict): Result dict from loading pipeline.
        Returns:
            dict: Result dict with images distorted.
        """
        imgs = results['img']
        new_imgs = []
        for img in imgs:
            assert img.dtype == np.float32, \
                'PhotoMetricDistortion needs the input image of dtype np.float32,'\
                ' please set "to_float32=True" in "LoadImageFromFile" pipeline'
            # random brightness
            if random.randint(2):
                delta = random.uniform(-self.brightness_delta,
                                    self.brightness_delta)
                img += delta

            # mode == 0 --> do random contrast first
            # mode == 1 --> do random contrast last
            mode = random.randint(2)
            if mode == 1:
                if random.randint(2):
                    alpha = random.uniform(self.contrast_lower,
                                        self.contrast_upper)
                    img *= alpha

            # convert color from BGR to HSV
            img = mmcv.bgr2hsv(img)

            # random saturation
            if random.randint(2):
                img[..., 1] *= random.uniform(self.saturation_lower,
                                            self.saturation_upper)

            # random hue
            if random.randint(2):
                img[..., 0] += random.uniform(-self.hue_delta, self.hue_delta)
                img[..., 0][img[..., 0] > 360] -= 360
                img[..., 0][img[..., 0] < 0] += 360

            # convert color from HSV to BGR
            img = mmcv.hsv2bgr(img)

            # random contrast
            if mode == 0:
                if random.randint(2):
                    alpha = random.uniform(self.contrast_lower,
                                        self.contrast_upper)
                    img *= alpha

            # randomly swap channels
            if random.randint(2):
                img = img[..., random.permutation(3)]
            new_imgs.append(img)
        results['img'] = new_imgs
        return results

    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(\nbrightness_delta={self.brightness_delta},\n'
        repr_str += 'contrast_range='
        repr_str += f'{(self.contrast_lower, self.contrast_upper)},\n'
        repr_str += 'saturation_range='
        repr_str += f'{(self.saturation_lower, self.saturation_upper)},\n'
        repr_str += f'hue_delta={self.hue_delta})'
        return repr_str


@PIPELINES.register_module()
class CustomCollect3D(object):
    """Collect data from the loader relevant to the specific task.
    This is usually the last stage of the data loader pipeline. Typically keys
    is set to some subset of "img", "proposals", "gt_bboxes",
    "gt_bboxes_ignore", "gt_labels", and/or "gt_masks".
    The "img_meta" item is always populated.  The contents of the "img_meta"
    dictionary depends on "meta_keys". By default this includes:
        - 'img_shape': shape of the image input to the network as a tuple \
            (h, w, c).  Note that images may be zero padded on the \
            bottom/right if the batch tensor is larger than this shape.
        - 'scale_factor': a float indicating the preprocessing scale
        - 'flip': a boolean indicating if image flip transform was used
        - 'filename': path to the image file
        - 'ori_shape': original shape of the image as a tuple (h, w, c)
        - 'pad_shape': image shape after padding
        - 'lidar2img': transform from lidar to image
        - 'depth2img': transform from depth to image
        - 'cam2img': transform from camera to image
        - 'pcd_horizontal_flip': a boolean indicating if point cloud is \
            flipped horizontally
        - 'pcd_vertical_flip': a boolean indicating if point cloud is \
            flipped vertically
        - 'box_mode_3d': 3D box mode
        - 'box_type_3d': 3D box type
        - 'img_norm_cfg': a dict of normalization information:
            - mean: per channel mean subtraction
            - std: per channel std divisor
            - to_rgb: bool indicating if bgr was converted to rgb
        - 'pcd_trans': point cloud transformations
        - 'sample_idx': sample index
        - 'pcd_scale_factor': point cloud scale factor
        - 'pcd_rotation': rotation applied to point cloud
        - 'pts_filename': path to point cloud file.
    Args:
        keys (Sequence[str]): Keys of results to be collected in ``data``.
        meta_keys (Sequence[str], optional): Meta keys to be converted to
            ``mmcv.DataContainer`` and collected in ``data[img_metas]``.
            Default: ('filename', 'ori_shape', 'img_shape', 'lidar2img',
            'depth2img', 'cam2img', 'pad_shape', 'scale_factor', 'flip',
            'pcd_horizontal_flip', 'pcd_vertical_flip', 'box_mode_3d',
            'box_type_3d', 'img_norm_cfg', 'pcd_trans',
            'sample_idx', 'pcd_scale_factor', 'pcd_rotation', 'pts_filename')
    """

    def __init__(self,
                 keys,
                 # Only fields this camera-only lane pipeline actually produces
                 # or consumes downstream. Keeping the list short also keeps the
                 # per-sample meta payload (and the dumped .pkl) small.
                 meta_keys=('filename', 'ori_shape', 'img_shape', 'pad_shape',
                            'crop_shape', 'scale_factor', 'lidar2img',
                            'cam_intrinsic', 'lidar2cam', 'img_norm_cfg',
                            'sample_idx', 'scene_token', 'can_bus',
                            'lidar2global_rotation')):
        self.keys = keys
        self.meta_keys = meta_keys

    def __call__(self, results):
        """Call function to collect keys in results. The keys in ``meta_keys``
        will be converted to :obj:`mmcv.DataContainer`.
        Args:
            results (dict): Result dict contains the data to collect.
        Returns:
            dict: The result dict contains the following keys
                - keys in ``self.keys``
                - ``img_metas``
        """
       
        data = {}
        img_metas = {}
      
        for key in self.meta_keys:
            if key in results:
                img_metas[key] = results[key]

        data['img_metas'] = DC(img_metas, cpu_only=True)
        for key in self.keys:
            data[key] = results[key]
        return data

    def __repr__(self):
        """str: Return a string that describes the module."""
        return self.__class__.__name__ + \
            f'(keys={self.keys}, meta_keys={self.meta_keys})'


@PIPELINES.register_module()
class RandomScaleImageMultiViewImage(object):
    """Random scale the image
    Args:
        scales
    """

    def __init__(self, scales=[]):
        self.scales = scales
        assert len(self.scales) == 1

    def __call__(self, results):
        """Call function to pad images, masks, semantic segmentation maps.
        Args:
            results (dict): Result dict from loading pipeline.
        Returns:
            dict: Updated result dict.
        """
        rand_scale = np.random.choice(self.scales)

        y_size = [int(img.shape[0] * rand_scale) for img in results['img']]
        x_size = [int(img.shape[1] * rand_scale) for img in results['img']]
        scale_factor = np.eye(4)
        scale_factor[0, 0] *= rand_scale
        scale_factor[1, 1] *= rand_scale
        results['img'] = [mmcv.imresize(img, (x_size[idx], y_size[idx]), return_scale=False) for idx, img in
                          enumerate(results['img'])]
        lidar2img = [scale_factor @ l2i for l2i in results['lidar2img']]
        cam_intrinsic = [scale_factor @ c2i for c2i in results['cam_intrinsic']]
        results['lidar2img'] = lidar2img
        results['cam_intrinsic'] = cam_intrinsic
        results['img_shape'] = [img.shape for img in results['img']]
        results['ori_shape'] = [img.shape for img in results['img']]
        results['scale_factor'] = [rand_scale for _ in results['img']]
        return results


    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(size={self.scales}, '
        return repr_str


@PIPELINES.register_module()
class BuildBEVGrid(object):
    """Build the per-sample BEV LUT inside the data loader.

    The grid is derived from the current sample's post-crop/letterbox
    ``lidar2img``, ``pad_shape``, target input resolution and requested BEV
    lattice. There is no global grid_path in the model. A geometric
    augmentation may set ``results['bev_grid_affine']`` to apply a normalized
    (x,y) affine after the projection.
    """

    def __init__(self, pc_range, bev_h, bev_w, num_z=2, stride=8,
                 cam_names=None, half_pixel='exact'):
        self.pc_range = [float(v) for v in pc_range]
        self.bev_h = int(bev_h)
        self.bev_w = int(bev_w)
        self.num_z = int(num_z)
        self.stride = int(stride)
        self.cam_names = None if cam_names is None else list(cam_names)
        self.half_pixel = half_pixel

    def __call__(self, results):
        if 'lidar2img' not in results:
            raise RuntimeError('BuildBEVGrid needs lidar2img')
        if 'pad_shape' not in results:
            raise RuntimeError('BuildBEVGrid must run after padding')
        from ...models.modules import bev_grid
        pad = np.asarray(results['pad_shape'][0]).reshape(-1)
        input_size = (int(pad[0]), int(pad[1]))
        lidar2img = np.asarray(results['lidar2img'])
        names = self.cam_names
        if names is None:
            names = list(bev_grid.DEFAULT_CAM_ORDER[:lidar2img.shape[0]])
        elif len(names) != lidar2img.shape[0]:
            raise ValueError('cam_names %d != lidar2img %d'
                             % (len(names), lidar2img.shape[0]))
        payload = bev_grid.build_constant_grid(
            pc_range=self.pc_range,
            bev_h=self.bev_h,
            bev_w=self.bev_w,
            num_z=self.num_z,
            lidar2img=lidar2img,
            input_size=input_size,
            stride=self.stride,
            cam_names=names,
            half_pixel=self.half_pixel)
        grid = payload['grid'].astype(np.float32)
        aff = results.get('bev_grid_affine')
        if aff is not None:
            sx, sy, ox, oy = [float(v) for v in aff]
            grid[..., 0] = grid[..., 0] * sx + ox
            grid[..., 1] = grid[..., 1] * sy + oy
        results['bev_grid'] = grid
        return results

    def __repr__(self):
        return '%s(stride=%d, bev=%dx%d)' % (
            self.__class__.__name__, self.stride, self.bev_h, self.bev_w)


@PIPELINES.register_module()
class ResizeMultiViewImage(object):
    """Letterbox every camera to fixed ``(height, width)`` without distortion.

    The image is scaled uniformly by ``width / old_w``. If the resulting height
    is larger than the target, rows are removed from the **top**; if it is
    smaller, black rows are appended at the **bottom**. The same affine is
    applied to ``lidar2img`` and ``cam_intrinsic`` so the projection stays
    aligned with the letterboxed image.

    A per-camera scale is required: ``CropFrontViewImageForAv2`` changes the
    front camera's height, so using camera 0's matrix for all seven cameras
    would silently mis-project the other six.
    """

    def __init__(self, height, width, pad_val=0):
        self.height = int(height)
        self.width = int(width)
        self.pad_val = pad_val

    def __call__(self, results):
        new_imgs = []
        new_lidar2img = []
        new_cam_intrinsic = []
        scale_factors = []
        for i, (img, l2i, c2i) in enumerate(zip(
                results['img'], results['lidar2img'],
                results['cam_intrinsic'])):
            old_h, old_w = img.shape[:2]
            if old_w <= 0 or old_h <= 0:
                raise ValueError('invalid image shape %r' % ((old_h, old_w),))
            # 保持宽高比：统一按目标宽度缩放，只做纵向 crop/pad。
            scale = float(self.width) / float(old_w)
            resized_h = int(round(old_h * scale))
            crop_top = max(0, resized_h - self.height)
            pad_bottom = max(0, self.height - resized_h)

            resized = mmcv.imresize(
                img, (self.width, resized_h), return_scale=False)
            if crop_top:
                # 高了：删掉图像上方，保留下方内容。
                resized = resized[crop_top:crop_top + self.height]
            elif pad_bottom:
                # 矮了：在图像下边补黑边，内容仍对齐到上方。
                pad = np.full((pad_bottom, self.width, resized.shape[2]),
                              self.pad_val, dtype=resized.dtype)
                resized = np.concatenate([resized, pad], axis=0)

            scale_mat = np.eye(4, dtype=np.float32)
            scale_mat[0, 0] = scale
            scale_mat[1, 1] = scale
            # Crop 只改变图像坐标系原点；pad 不改变原点。
            crop_mat = np.eye(4, dtype=np.float32)
            crop_mat[1, 3] = -float(crop_top)
            transform = crop_mat @ scale_mat

            new_imgs.append(resized)
            new_lidar2img.append(transform @ np.asarray(l2i, dtype=np.float32))
            new_cam_intrinsic.append(
                transform @ np.asarray(c2i, dtype=np.float32))
            scale_factors.append((scale, scale))

        results['img'] = new_imgs
        results['lidar2img'] = new_lidar2img
        results['cam_intrinsic'] = new_cam_intrinsic
        results['img_shape'] = [img.shape for img in new_imgs]
        results['scale_factor'] = scale_factors
        return results

    def __repr__(self):
        return '%s(height=%d, width=%d, letterbox=True)' % (
            self.__class__.__name__, self.height, self.width)

@PIPELINES.register_module()
class GridMaskMultiViewImage(object):
    def __init__(self, use_h=True, use_w=True, rotate=1, offset=False, ratio=0.5, mode=1, prob=0.7):
        self.use_h = use_h
        self.use_w = use_w
        self.rotate = rotate
        self.offset = offset
        self.ratio = ratio
        self.mode = mode
        self.prob = prob

    def __call__(self, results):
        if np.random.rand() > self.prob:
            return results

        imgs = results['img']
        h = imgs[0].shape[0]
        w = imgs[0].shape[1]

        hh = int(1.5*h)
        ww = int(1.5*w)
        d = np.random.randint(2, h)
        l = min(max(int(d * self.ratio + 0.5), 1), d - 1)
        mask = np.ones((hh, ww), np.float32)
        st_h = np.random.randint(d)
        st_w = np.random.randint(d)

        if self.use_h:
            for i in range(hh//d):
                s = d*i + st_h
                t = min(s + l, hh)
                mask[s:t,:] *= 0
        if self.use_w:
            for i in range(ww//d):
                s = d*i + st_w
                t = min(s + l, ww)
                mask[:,s:t] *= 0

        if self.rotate > 1:
            r = np.random.randint(self.rotate)
            mask = mmcv.imrotate(mask, r)

        mask = mask[(hh-h)//2:(hh-h)//2+h, (ww-w)//2:(ww-w)//2+w]

        if self.mode == 1:
            mask = 1-mask
        mask = np.expand_dims(mask, axis=-1)

        for img in imgs:
            img *= mask
        results['img'] = imgs

        return results


@PIPELINES.register_module()
class CropFrontViewImageForAv2(object):

    def __init__(self, crop_h=(356, 1906)):
        self.crop_h = crop_h

    def _crop_img(self, results):
        results['ori_shape'] = [img.shape for img in results['img']]
        results['img'][0] = results['img'][0][self.crop_h[0]:self.crop_h[1]]
        results['img_shape'] = [img.shape for img in results['img']]
        results['crop_shape'][0] = np.array([0, self.crop_h[0]])

    def _crop_cam_intrinsic(self, results):
        results['cam_intrinsic'][0][1, 2] -= self.crop_h[0]
        results['lidar2img'][0] = results['cam_intrinsic'][0] @ results['lidar2cam'][0]

    def __call__(self, results):
        """Crop the front camera and update its projection matrix.

        Only camera 0 (``ring_front_center``) is cropped; the other six keep
        their full image. ``lidar2img[0]`` is recomputed from the adjusted
        intrinsic so the LUT and the features stay aligned.
        """
        self._crop_img(results)
        self._crop_cam_intrinsic(results)
        return results
