# Temporal module v2: how to use it

Weights (full model = spatial model + temporal module, same format for all seeds):
docs/temporal_v2/weights/temporal_spatial_v2_seed{0,1,2}.pth

Load in PyTorch:
    from models.spatial_model import SpatialSaliencyModel
    from models.temporal_spatial import TemporalSpatialModel
    m = TemporalSpatialModel(SpatialSaliencyModel(pretrained=False), hid_ch=64)
    sd = torch.load(path, map_location="cpu"); m.load_state_dict(sd.get("model", sd)); m.eval()

Streaming ONNX model (one frame per call): docs/temporal_v2/temporal_spatial_stream_v2.onnx
Export script: evaluation/export_onnx.py (checks ONNX against PyTorch, max diff ~6e-07)

Inputs (float32 unless noted):
  frame   (1,3,192,256)  RGB in [0,1]; ImageNet normalisation is done inside the model
  flow    (1,2,6,8)      optical flow current->previous frame, in feature-map pixels (Farneback, see motion/optical_flow.py)
  reset   (1,) bool      True on the first frame of a video and at a detected scene cut
  h_prev  (1,64,6,8)     previous hidden state; zeros on the first frame
Outputs:
  saliency (1,1,192,256) saliency map in [0,1]
  h_new    (1,64,6,8)    pass back as h_prev for the next frame

First frame of a video: reset=True, flow zeros, h_prev zeros.
Scene cuts: causal HSV histogram detector (scene_detection/histogram_cut.py, 32x32 bins, Bhattacharyya distance, threshold 0.5); on a cut set reset=True.
Speed (laptop CPU): model 3.3 ms per frame with ONNX Runtime, Farneback flow about 12.8 ms.
Size: 5.26 MB fp32.
