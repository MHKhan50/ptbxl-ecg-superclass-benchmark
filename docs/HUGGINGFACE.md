# Hugging Face release

- Model: [MHkhan50/ptbxl-ecg-resnet](https://huggingface.co/MHkhan50/ptbxl-ecg-resnet): ResNet seed 23 (lowest validation loss of five seeds), `config.json` with lead order, training-fold normalisation, thresholds and abstention rule.

Sources are in `hf/model/` and `hf/space/`. The normalisation statistics come from `notebooks/ptbxl_normalisation_stats.ipynb` (copy in `results/kaggle-2026-11-19/normalisation.json`). Upload:

```bash
pip install huggingface_hub
hf auth login                      # write token, entered in the terminal only
python scripts/upload_hf.py --weights path/to/resnet_s23_best.pt   # checkpoint, config, model card
python scripts/export_onnx.py                                       # ONNX file, examples, Space
```

- Demo: [MHkhan50/ecg-superclass-check](https://huggingface.co/spaces/MHkhan50/ecg-superclass-check), a static Space: the ONNX model runs in the browser with ONNX Runtime Web, so no server is needed and uploaded ECGs stay on the user's computer. `export_onnx.py` checks the ONNX output against PyTorch and stores reference scores for the example records; the page shows the difference when an example is scored.

The Space holds three PTB-XL 1.0.3 records (00001–00003, CC BY 4.0, written by `export_onnx.py` from PhysioNet) as examples; no other PTB-XL signals are uploaded and none are in this repository.
