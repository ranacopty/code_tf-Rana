import tensorflow as tf
import io
import scipy.io as sio
import mat73
import numpy as np
import matplotlib.pyplot as plt
import math
from tqdm import tqdm
import keras
import tensorflow as tf
from keras.saving import register_keras_serializable
import sys
from preprocess import *
from joblib import Parallel, delayed
from tensorflow.python.client import device_lib



@register_keras_serializable(package="metrics_losses")
class TumorMAE(tf.keras.metrics.Metric):
    def __init__(self, depth_padding=10.0, name="tumor_mae", **kwargs):
        super().__init__(name=name, **kwargs)
        self.depth_padding = depth_padding
        self.total = self.add_weight(name="total", initializer="zeros")
        self.count = self.add_weight(name="count", initializer="zeros")

    def update_state(self, y_true, y_pred, sample_weight=None):
        mask = tf.not_equal(y_true, self.depth_padding)
        err  = tf.abs(y_true - y_pred)
        masked_err = tf.boolean_mask(err, mask)
        value = tf.cond(
            tf.size(masked_err) > 0,
            lambda: tf.reduce_mean(masked_err),
            lambda: tf.constant(0.0)
        )
        self.total.assign_add(value)
        self.count.assign_add(1.0)

    def result(self):
        return self.total / self.count
    

def test_load_model(model_path, fx_no=None):
    model = keras.models.load_model(model_path, safe_mode=True)

    if fx_no is not None:
        fx_no = fx_no
    else:
        fx_no = 6

    input_1 = tf.constant(np.ones((1, 101, 101, 2), dtype=np.float32))
    input_2 = tf.constant(np.ones((1, 101, 101, fx_no, 1), dtype=np.float32))

    output = model([input_1, input_2], training=False)

    print(output[0].shape)
    print(output[1].shape)


def draw_pred(gt_depth, pred_depth):
  fig, ax = plt.subplots(1, 3, figsize=(15, 5))
  v_min = min(np.min(gt_depth), np.min(pred_depth))
  v_max = max(np.max(gt_depth), np.max(pred_depth))
  im0 = ax[0].imshow(gt_depth, cmap='viridis', vmin=v_min, vmax=v_max)
  ax[0].set_title('Ground Truth')
  ax[1].imshow(pred_depth, cmap='viridis', vmin=v_min, vmax=v_max)
  ax[1].set_title('Prediction')
  im2 = ax[2].imshow(gt_depth - pred_depth, cmap='Purples')
  ax[2].set_title('Difference')
  cbar = fig.colorbar(im0, ax=ax[0:2], orientation='vertical')
  cbar.set_label('Depth')
  cbar_err = fig.colorbar(im2, ax=ax[2], orientation='vertical')
  cbar_err.set_label('Error')
  plt.show()


def load_phantom_data(path, fx_idx = None):
    def scale_data(data_dict, params):
        scaled_data_dict = {}
        for key, items in data_dict.items():
            if key != "optical_props" and key != "op":
                scaled_data_dict[key] = items * params[key]
        return scaled_data_dict
    
    def select_fx(arr, fx_idx):

        if fx_idx is None:
            return arr

        fx_idx = np.asarray(fx_idx, dtype=int)
        arr = np.asarray(arr)

        if arr.ndim >= 2 and arr.shape[-1] == 1 and arr.shape[-2] >= fx_idx.max() + 1:
            return np.take(arr, fx_idx, axis=-2)

        if arr.ndim >= 1 and arr.shape[-1] >= fx_idx.max() + 1:
            return np.take(arr, fx_idx, axis=-1)

        return arr

    try:
        data = mat73.loadmat(path)
    except TypeError as e:
        if "is not a MATLAB 7.3 file" in str(e):
            print("Not a MATLAB 7.3 file — loading with scipy.io.loadmat() instead.")
            data = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
        else:
             raise
    
    try:
        fluorescence = data['F']
        optical_props = data['OP']
        depth = data['DF']
        concentration_fluor = data['QF']
        reflectance = data['RE']
    except KeyError:
        print("One or more required keys ('F', 'OP', 'DF', 'QF', 'RE') not found in the .mat file.")
        fluorescence = data['fluorescence']
        optical_props = data['optical_props']
        depth = data['depth']
        concentration_fluor = data['concentration_fluor']
        reflectance = data['reflectance']

    if fx_idx is not None:
        fluorescence = select_fx(fluorescence, fx_idx)
        reflectance  = select_fx(reflectance, fx_idx)

    output = {
        'fluorescence': fluorescence,
        'reflectance': reflectance,
        'depth': depth,
        'mu_a': optical_props[..., 0],
        'mu_s': optical_props[..., 1],
        'concentration_fluor': concentration_fluor
    }
    scale_params = {
    'fluorescence': 10e3,
    'mu_a': 10,
    'mu_s': 1,
    'depth': 1,
    'concentration_fluor': 1,
    'reflectance': 1,
    }
    

    return scale_data(output, scale_params)



from skimage.filters import threshold_otsu
def pred_phantom_1(model, phantom_data, idx, draw=False, depth_padding=10.0, thresh =True):
    fl = phantom_data['fluorescence'][[idx], ...]
    mua = phantom_data['mu_a'][[idx], ...]
    mus = phantom_data['mu_s'][[idx], ...]
    op = np.stack([mua, mus], axis=-1)
    conc_fluor = phantom_data['concentration_fluor'][[idx], ...]
    reflectance = phantom_data['reflectance'][[idx], ...]
    depth = phantom_data['depth'][[idx], ...]
    depth[depth==0] = depth_padding

    input1 = tf.convert_to_tensor(op, dtype=tf.float32)
    input2 = tf.convert_to_tensor(fl, dtype=tf.float32)

    outputs = model([input1, input2], training=False)

    pred_conc = outputs[0].numpy()
    pred_depth = outputs[1].numpy()

    if thresh:
      print("using otsu thresh")
      otsu_thresh = threshold_otsu(pred_depth[0])
      thresh = otsu_thresh + 0.5
      mask = pred_depth[0] < thresh
      #print("removing only 10s (padding)")
      #mask = ~np.isclose(pred_depth[0], 10.0, atol=1e-3)
      masked_img = np.where(mask, pred_depth[0], 0)

    else:
      pred_depth_masked = np.where(pred_conc[0] < np.float32(0.1), 10.0, pred_depth[0])
      #pred_depth_masked = np.where(pred_depth_masked >= np.float32(10.0), 0, pred_depth_masked)
      masked_img = pred_depth_masked

    gt = depth[0].copy()
    #gt[gt==depth_padding]=0
    #max_gt = np.max(gt[gt!=depth_padding])
    #p = masked_img.copy()


    valid_mask = (depth[0] != depth_padding)
    min_gt_value = np.min(depth[0][valid_mask]) if np.any(valid_mask) else np.nan
    #pattern = [2, 4, 6, 8]
    #min_gt_value = pattern[idx % 4]
    #min_pred_value = np.min(pred_depth[0][valid_mask] [pred_depth[0][valid_mask] > 0]) if np.any(valid_mask) else np.nan
    min_pred_value = np.min(masked_img[valid_mask] [masked_img[valid_mask] > 0]) if np.any(valid_mask) else np.nan
    err_min = np.abs(min_gt_value - min_pred_value) if np.isfinite(min_gt_value) and np.isfinite(min_pred_value) else np.nan

    # min_gt_idx = np.unravel_index(np.nanargmin(depth[0][valid_mask]), depth[0].shape) if np.any(valid_mask) else None    
    # min_pred_idx = np.unravel_index(np.argmin(masked_img[valid_mask][masked_img[valid_mask] > 0]), masked_img[0].shape) if np.any(valid_mask) else None

    depth_arr = depth[0].flatten()
    pred_depth_arr = pred_depth[0].flatten()

    #min_gt_value = np.min(depth_arr)
    #min_gt_px = np.argmin(depth_arr)
    #min_pred_value = np.min(pred_depth_arr)
    #min_pred_px = np.argmin(pred_depth_arr)
    #err_min = np.abs(min_gt_value-min_pred_value)
    print(f"Diff： {err_min}") if draw else None

    draw_pred(gt, masked_img) if draw else None

    gt_conc_2d   = np.squeeze(conc_fluor[0])
    pred_conc_2d = np.squeeze(pred_conc[0])  

    return err_min, gt, masked_img, gt_conc_2d, pred_conc_2d


def parallel(model, phantom_data, thresh =False):
    #call
    length = len(phantom_data['fluorescence'])
    res = Parallel(n_jobs = 10, prefer = "threads", verbose = 10)( delayed(pred_phantom_1)(model, phantom_data, i, draw=False, depth_padding=10.0, thresh = thresh) 
                                for i in range(length))
    return res


def plot_depth_maps(res, mask_type = "otsu", padding_val = 10.0, max_rows = None, save_dir = None):
    if res is None or len(res) == 0:
        print("No results to plot.")
        return
    
    data = res[:max_rows] if max_rows is not None else res
    
    per_img_mae = []
    for (_, gt, pred, _, _) in data:
        valid = (gt != padding_val)
        if np.any(valid):
            per_img_mae.append(np.mean(np.abs(gt[valid] - pred[valid])))
        else:
            per_img_mae.append(np.nan)

    avg_mae = np.nanmean(per_img_mae)
    print(f"Average per-image MAE (excluding padding=={padding_val}): {avg_mae:.4f}")

    n = len(data)
    fig, ax = plt.subplots(n, 3, figsize=(12*3, n*3.6))
    if n == 1:  # make indexing consistent
        ax = np.array([ax])

    for idx, (err_min, gt, pred, _, _) in enumerate(data):
        valid = (gt != padding_val)
        err_map = np.abs(gt - pred) * valid  # zero out padded pixels for display

        # Depth colormap scaling per-sample (keeps GT/Pred comparable within row)
        v_min = min(np.min(gt[valid]) if np.any(valid) else np.min(gt),
                    np.min(pred[valid]) if np.any(valid) else np.min(pred))
        v_max = max(np.max(gt[valid]) if np.any(valid) else np.max(gt),
                    np.max(pred[valid]) if np.any(valid) else np.max(pred))

        e_max = np.max(err_map) if np.any(valid) else np.max(np.abs(gt - pred))

        # --- GT ---
        im0 = ax[idx, 0].imshow(gt, cmap='viridis', vmin=v_min, vmax=v_max)
        ax[idx, 0].set_title(f'GT #{idx}')
        cbar0 = fig.colorbar(im0, ax=ax[idx, 0])
        cbar0.set_label('Depth (mm)')

        # --- Pred (masked) ---
        im1 = ax[idx, 1].imshow(pred, cmap='viridis', vmin=v_min, vmax=v_max)
        ax[idx, 1].set_title(f'Pred #{idx} ({mask_type})')
        cbar1 = fig.colorbar(im1, ax=ax[idx, 1])
        cbar1.set_label('Depth (mm)')

        # --- Error map ---
        im2 = ax[idx, 2].imshow(err_map, cmap='magma', vmin=0, vmax=e_max if e_max > 0 else 1e-6)
        ax[idx, 2].set_title(f'Error #{idx} | MAE={per_img_mae[idx]:.4f} | min-err={err_min:.4f}')
        cbar2 = fig.colorbar(im2, ax=ax[idx, 2])
        cbar2.set_label('Absolute Error (mm)')

        for j in range(3):
            ax[idx, j].set_xticks([])
            ax[idx, j].set_yticks([])

        if save_dir is not None:
            import os
            os.makedirs(save_dir, exist_ok=True)
            row_fig = plt.figure(figsize=(12*3, 3.6))
            row_axes = [row_fig.add_subplot(1,3,k+1) for k in range(3)]
            row_axes[0].imshow(gt, cmap='viridis', vmin=v_min, vmax=v_max); row_axes[0].set_title('GT')
            row_axes[1].imshow(pred, cmap='viridis', vmin=v_min, vmax=v_max); row_axes[1].set_title(f'Pred ({mask_type})')
            row_axes[2].imshow(err_map, cmap='magma', vmin=0, vmax=e_max if e_max > 0 else 1e-6); 
            row_axes[2].set_title(f'Error | MAE={per_img_mae[idx]:.4f}')
            for a in row_axes:
                a.set_xticks([]); a.set_yticks([])
            row_fig.tight_layout()
            row_fig.savefig(os.path.join(save_dir, f"sample_{idx:03d}.png"), dpi=150)
            plt.close(row_fig)

    plt.subplots_adjust(left=0.04, right=0.98, top=0.94, bottom=0.06, wspace=0.25, hspace=0.35)
    plt.tight_layout(); plt.show()

    return np.array(per_img_mae), avg_mae


def draw_concentration_maps(res, max_rows=None, save_dir=None):
    if not res:
        print("No results to draw.")
        return np.array([]), np.nan

    # ensure concentration maps exist
    if len(res[0]) < 5:
        raise ValueError("Concentration maps not found in res tuples. "
                         "Make sure pred_phantom_1 returns gt_conc and pred_conc as items 3 and 4.")

    data = res[:max_rows] if max_rows else res
    n = len(data)

    fig, ax = plt.subplots(n, 3, figsize=(14, 3.6 * n))
    if n == 1:
        ax = np.array([ax])

    maes = []
    for i, item in enumerate(data):
        gt_conc  = item[3]
        pred_conc = item[4]
        err_map = np.abs(gt_conc - pred_conc)
        mae = float(np.mean(err_map))
        maes.append(mae)

        vmin = min(gt_conc.min(), pred_conc.min())
        vmax = max(gt_conc.max(), pred_conc.max())

        im0 = ax[i, 0].imshow(gt_conc,  cmap="viridis", vmin=vmin, vmax=vmax); ax[i, 0].set_title(f"GT QF #{i}")
        im1 = ax[i, 1].imshow(pred_conc, cmap="viridis", vmin=vmin, vmax=vmax); ax[i, 1].set_title(f"Pred QF #{i}")
        im2 = ax[i, 2].imshow(err_map,  cmap="magma");                      ax[i, 2].set_title(f"|GT-Pred|  MAE={mae:.4f}")

        for c in range(3):
            ax[i, c].set_xticks([]); ax[i, c].set_yticks([])

        cb0 = fig.colorbar(im0, ax=ax[i, 0]); cb0.set_label("Conc (µg/mL)")
        cb1 = fig.colorbar(im1, ax=ax[i, 1]); cb1.set_label("Conc (µg/mL)")
        cb2 = fig.colorbar(im2, ax=ax[i, 2]); cb2.set_label("Abs Error (µg/mL)")

        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            base = f"conc_{i:03d}"
            plt.imsave(os.path.join(save_dir, f"{base}_gt.png"),   gt_conc,  cmap="viridis", vmin=vmin, vmax=vmax)
            plt.imsave(os.path.join(save_dir, f"{base}_pred.png"), pred_conc, cmap="viridis", vmin=vmin, vmax=vmax)
            plt.imsave(os.path.join(save_dir, f"{base}_err.png"),  err_map,  cmap="magma")

    avg_mae = float(np.mean(maes)) if maes else np.nan
    plt.tight_layout(); plt.show()
    return np.array(maes), avg_mae

    
def plot_multi(res_mcx_no_drop =None, res_mcx_drop =None, res_DT =None, phantom_data =None, mask_type = "otsu"):
  if res_mcx_no_drop is None and res_mcx_drop is None and res_DT is None and phantom_data is None:
    print("Please provide at least one required arguments.")
    return
 
 
  fig, ax = plt.subplots(200, 2, figsize=(12*2,200*4))
  for idx, (i) in enumerate((res_mcx_no_drop)):
      gt_depth = i[1]
      pred_depth_i = i[2]
      """     pred_depth_j = j[2]
      pred_depth_k = k[2]"""
      v_min = min(np.min(gt_depth), np.min([pred_depth_i]))
      v_max = max(np.max(gt_depth), np.max([pred_depth_i]))
 
      im0 = ax[idx, 0].imshow(gt_depth, cmap='viridis', vmin=v_min, vmax=v_max)
      ax[idx, 0].set_title('Ground Truth')
      ax[idx, 1].imshow(pred_depth_i, cmap='viridis', vmin=v_min, vmax=v_max)
      ax[idx, 1].set_title('DT hikaru')
      """ax[idx, 2].imshow(pred_depth_j, cmap='viridis', vmin=v_min, vmax=v_max)
      ax[idx, 2].set_title('MCX Dropout')
      ax[idx, 3].imshow(pred_depth_k, cmap='viridis', vmin=v_min, vmax=v_max)
      ax[idx, 3].set_title('DT')"""
      cbar = fig.colorbar(im0, ax=ax[idx, :], orientation='vertical')
      cbar.set_label('Depth')
 
  fig.suptitle(f'Phantom Data Predictions mask with = {mask_type}')
  plt.show()


def plot_true_vs_pred_min_depth(res, padding_val=10.0, title="True vs Predicted Minimum Depths"):
    first = res[0]

    gt_mins = []
    pred_mins = []

    for _, gt, pred, _, _ in res:
        # Compute mins in the same way as pred_phantom_1
        valid = (gt != padding_val)
        if np.any(valid):
            gt_mins.append(np.min(gt[valid]))
            pred_valid_vals = pred[valid]
            pred_valid_vals = pred_valid_vals[pred_valid_vals > 0]
            pred_mins.append(np.min(pred_valid_vals) if pred_valid_vals.size else np.nan)
        else:
            gt_mins.append(np.nan)
            pred_mins.append(np.nan)
    gt_mins = np.asarray(gt_mins, dtype=float)
    pred_mins = np.asarray(pred_mins, dtype=float)

    # Drop NaN pairs
    valid = np.isfinite(gt_mins) & np.isfinite(pred_mins)
    gt_mins = gt_mins[valid]
    pred_mins = pred_mins[valid]

    # Metrics
    mae  = float(np.mean(np.abs(gt_mins - pred_mins))) if gt_mins.size else np.nan
    corr = float(np.corrcoef(gt_mins, pred_mins)[0, 1]) if gt_mins.size > 1 else np.nan

    # Plot
    plt.figure(figsize=(7, 7))
    plt.scatter(gt_mins, pred_mins, alpha=0.75, label='Samples')
    lo = float(min(gt_mins.min(), pred_mins.min()))
    hi = float(max(gt_mins.max(), pred_mins.max()))
    plt.plot([lo, hi], [lo, hi], 'r--', linewidth=2, label='Ideal (y = x)')
    plt.xlim(lo, hi); plt.ylim(lo, hi)
    plt.xlabel("True Minimum Depth (mm)")
    plt.ylabel("Predicted Minimum Depth (mm)")
    plt.title(f"{title}\nmin error = {mae:.4f}, corr = {corr:.4f}")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    return {"gt_mins": gt_mins, "pred_mins": pred_mins, "mae": mae, "corr": corr}


def mark_min_depths(gt, masked_img, depth_padding = 10.0):
    valid_mask = (gt != depth_padding)  # Mask to exclude the padding values (depth_padding)
    valid_pred_mask = (masked_img > 0)
    combined_mask = valid_mask & valid_pred_mask

    # Apply mask to ground truth depth map
    gt_masked = np.where(valid_mask, gt, np.nan)

    min_gt_value = np.nanmin(gt[valid_mask])  # Minimum value in ground truth after masking
    min_gt_idx = np.unravel_index(np.nanargmin(gt_masked), gt_masked.shape)  # Index of minimum value
    
    pred_masked = np.where(combined_mask, masked_img, np.nan)

    #pred_masked = pred_masked[pred_masked > 0]
    min_pred_value = np.nanmin(masked_img[valid_mask] [masked_img[valid_mask] > 0])  # Minimum value in predicted depth
    min_pred_idx = np.unravel_index(np.nanargmin(pred_masked), pred_masked.shape)

    # Plot the ground truth and predicted depth maps
    fig, ax = plt.subplots(1, 2, figsize=(12, 6))

    # Ground truth plot
    im0 = ax[0].imshow(gt, cmap='viridis')
    ax[0].scatter(min_gt_idx[1], min_gt_idx[0], color='red', marker='x', label=f"Min GT: {min_gt_idx} (value={min_gt_value:.2f})")
    ax[0].set_title('Ground Truth Depth')
    ax[0].legend()

    # Predicted depth plot
    im1 = ax[1].imshow(masked_img, cmap='viridis')
    ax[1].scatter(min_pred_idx[1], min_pred_idx[0], color='magenta', marker='x', label=f"Min Pred: {min_pred_idx} (value={min_pred_value:.2f})")
    ax[1].set_title('Predicted Depth')
    ax[1].legend()

    # Show the colorbars
    cbar0 = fig.colorbar(im0, ax=ax[0])
    cbar0.set_label('Depth (mm)')

    cbar1 = fig.colorbar(im1, ax=ax[1])
    cbar1.set_label('Depth (mm)')

    # Display the plot
    plt.tight_layout()
    plt.show()

    # Return the minimum depths and their coordinates
    return min_gt_value, min_gt_idx, min_pred_value, min_pred_idx



if __name__ == "__main__":
    

    print(tf.test.is_built_with_cuda())
    print(tf.config.list_physical_devices("GPU"))
    print("Python:", sys.executable)
    print("TF version:", tf.__version__)
    print("CUDA built with:", tf.sysconfig.get_build_info().get("cuda_version"))
    print("cuDNN built with:", tf.sysconfig.get_build_info().get("cudnn_version"))

    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            print(gpus)
            tf.config.set_visible_devices(gpus[0], 'GPU')
            tf.config.experimental.set_memory_growth(gpus[0], True)
        except RuntimeError as e:
            print(e)

    def get_available_devices():
        local_device_protos = device_lib.list_local_devices()
        return [x.name for x in local_device_protos]

    print(get_available_devices())

    #test loading the model
    model_path_DT = "model.keras"
    #model_path_drive = "/content/drive/MyDrive/GTxPython/new_ckpt_unet/hikaru_2d_pad20/model.keras"

    test_load_model(model_path_DT)
    
    mcx_drop = '/mnt/c/Users/Arthur Zhou/GitHub/gtx_victor/code_tf/model_params/hikaru_dropout_pad10_noTBR/model.keras'
    mcx_no_drop = '/mnt/c/Users/Arthur Zhou/GitHub/gtx_victor/code_tf/model_params/hikaru_pad10_noTBR/model.keras'

    model = keras.models.load_model(model_path_DT, safe_mode=True)

    #load pahntoms
    drive_path = '/content/drive/MyDrive/GTxPython/data/phantom/phantom_data_corrected.mat'
    local_path = "/mnt/c/Users/Rana Copty/OneDrive - UHN/GTx - DalyShare/ImageData/DL/20221220_AWS/SubmarineTestingDataAll/20250107_20_mandolin_countours_shift_0_10_tumour_1_21_PpIX/DL_nImages200.mat"
    phantom_data = load_phantom_data(local_path)

    #call
    res = parallel(model, phantom_data, thresh =True)


 
    """plot_multi(res_mcx_no_drop, res_mcx_drop, res_DT, phantom_data)
    plot_multi(res_mcx_no_drop_mask, res_mcx_drop_mask, res_DT_mask, phantom_data, mask_type ="F conc")
    """
    
    #plot_multi_interactive(res_mcx_no_drop=res, mask_type="f", per_page=10)
    #plot_multi(res_mcx_no_drop = res, phantom_data = phantom_data, mask_type = "f")


